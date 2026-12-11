// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.F.6`: Pre-Compiled `ToolArgGrammarAutomaton` inside `OnceLock<ToolSpec>`
//! constraining discriminated-union `action` tags and `CompactId` prefixes (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`)
//! during `<tool_call>` decoding.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    Policy, ToolRegistry,
    grammar_automaton::{GrammarDecodeField, GrammarRejection, ToolArgGrammarAutomaton},
    types::ToolName,
};

#[test]
fn test_tool_arg_grammar_automaton_masks_invalid_actions_and_malformed_compact_ids() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let manage_tasks_tool = registry
        .get(&ToolName::new("manage_tasks"))
        .expect("manage_tasks must be registered");
    let spec = manage_tasks_tool.spec();

    // 1. Verify OnceLock pointer stability on ToolSpec::grammar_automaton
    let g1 = spec.grammar_automaton();
    let g2 = spec.grammar_automaton();
    assert!(
        Arc::ptr_eq(g1, g2),
        "ToolSpec::grammar_automaton() must return the same OnceLock<Arc<ToolArgGrammarAutomaton>>"
    );
    assert!(
        !g1.allowed_actions().is_empty(),
        "manage_tasks grammar automaton must extract discriminated-union action variants"
    );

    // 2. Verify streaming token masking for `action` field masks out invalid actions before emission
    let action_candidates = &[
        "status\"",
        "wait_for\"",
        "cancel\"",
        "await_tasks\"",
        "drop_database\"",
        "reboot\"",
    ];
    let action_mask = g1.mask_token_candidates(
        &GrammarDecodeField::ActionTag { current_prefix: "" },
        action_candidates,
    );
    assert_eq!(
        action_mask,
        vec![true, true, true, false, false, false],
        "invalid action tags ('await_tasks', 'drop_database', 'reboot') must be masked out before emission"
    );

    // Prefix-level streaming mask when `"wait_"` has already been emitted
    let partial_action_candidates = &["for\"", "all\"", "forever\""];
    let partial_mask = g1.mask_token_candidates(
        &GrammarDecodeField::ActionTag {
            current_prefix: "wait_",
        },
        partial_action_candidates,
    );
    assert_eq!(
        partial_mask,
        vec![true, false, false],
        "only 'for\"' completes a valid action from prefix 'wait_'"
    );

    // 3. Verify streaming token masking for `CompactId` (`^(task|sub|tmr|qst|int|evt)_[0-9a-f]+$`)
    let id_candidates = &[
        "task_0123abcd\"",
        "sub_deadbeef01\"",
        "tmr_cafebabe\"",
        "qst_9a8b\"",
        "int_7c6d\"",
        "evt_5e4f\"",
        "task_\"",
        "task_UPPERCASE\"",
        "job_0123abcd\"",
        "cron_1234\"",
        "../../etc/passwd\"",
    ];
    let id_mask = g1.mask_token_candidates(
        &GrammarDecodeField::CompactHandleId { current_prefix: "" },
        id_candidates,
    );
    assert_eq!(
        id_mask,
        vec![
            true, true, true, true, true, true, false, false, false, false, false
        ],
        "malformed handle IDs must be masked out before emission"
    );

    // Prefix-level streaming mask when `"task_"` has already been emitted
    let hex_candidates = &["01af", "99ff\"", "g012", "-123", "\"", "ABCD"];
    let hex_mask = g1.mask_token_candidates(
        &GrammarDecodeField::CompactHandleId {
            current_prefix: "task_",
        },
        hex_candidates,
    );
    assert_eq!(
        hex_mask,
        vec![true, true, false, false, false, false],
        "after 'task_', only lowercase hex digits [0-9a-f]+ may be emitted"
    );

    // 4. Verify structured validation rejects invalid action tags and malformed handle IDs
    let valid_call = serde_json::json!({
        "action": "wait_for",
        "handles": ["task_0123456789abcdef", "sub_fedcba9876543210", "tmr_a1b2c3d4"]
    });
    assert_eq!(g1.validate_tool_call(&valid_call), Ok(()));

    let invalid_action_call = serde_json::json!({
        "action": "await_tasks",
        "handles": ["task_0123456789abcdef"]
    });
    assert!(matches!(
        g1.validate_tool_call(&invalid_action_call),
        Err(GrammarRejection::InvalidActionTag { ref invalid_action, .. }) if invalid_action == "await_tasks"
    ));

    let malformed_handle_call = serde_json::json!({
        "action": "cancel",
        "handle_id": "invalid_prefix_1234"
    });
    assert!(matches!(
        g1.validate_tool_call(&malformed_handle_call),
        Err(GrammarRejection::MalformedCompactId { ref field_name, ref malformed_id, .. })
            if field_name == "handle_id" && malformed_id == "invalid_prefix_1234"
    ));
    assert!(!ToolArgGrammarAutomaton::is_valid_compact_id(
        "invalid_prefix_1234"
    ));
    assert!(ToolArgGrammarAutomaton::is_valid_compact_id(
        "evt_0123456789abcdef"
    ));
}

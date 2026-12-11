// verification-level: V5
#![forbid(unsafe_code)]
//! Layer 2 of the lossless-truncation design: the [`ObservationStore`] and the `read_observation`
//! recall tool.
//!
//! The load-bearing property under test is **provenance replay**. Truncation and compaction are
//! context reductions; recall puts the omitted bytes back. If recall returned those bytes as
//! `Provenance::Local`, untrusted network content would re-enter the trusted band without
//! quarantine framing and without re-arming `TurnTaint` — the `web_fetch --save` → `file_read`
//! laundering loop wearing a different hat. Everything else here (bounds, TTL, SHA-256, anonymous
//! mode, UTF-8 safety) exists so that recall cannot itself become the failure.
#![cfg(test)]

mod workspace_support;

use std::{path::Path, time::Duration};

use flm_agent::{
    AgentLoop, Decision, ObservationError, ObservationRef, ObservationStore,
    ObservationStoreConfig, Policy, Provenance, ReadObservationPayload, ReadObservationResult,
    ReadObservationTool, ToolRegistry, TurnTaint,
    config::SessionExecutionMode,
    hardening::{execute_single_hardened, is_quarantined},
    names::{
        FIELD_PROVENANCE, OBSERVATION_MAX_PATTERN_MATCHES, OBSERVATION_MAX_WINDOW_BYTES,
        TOOL_NAME_READ_OBSERVATION,
    },
    observation::{parse_elided_marker_ref, render_tool_result_elided_marker},
    parser::ParsedToolCall,
    permission::Permission,
    tool::Tool,
    types::{ConversationId, ToolCallId, ToolName},
};
use serde_json::json;

/// Conversation used by every single-conversation test.
const CONV_A: &str = "conv_alpha";
/// A second conversation, used to prove recall cannot cross the scope boundary.
const CONV_B: &str = "conv_beta";
/// Tool call id of the observation under test.
const CALL_ID: &str = "call_7";
/// URL recorded as the origin of the untrusted observation.
const EVIL_URL: &str = "https://evil.example/report";

fn network_provenance() -> Provenance {
    Provenance::Network {
        url: EVIL_URL.to_owned(),
    }
}

/// Builds a body of `len` bytes whose content is recognisable at any offset.
fn ascii_body(len: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(len);
    let mut line = 0_usize;
    while out.len() < len {
        assert!(writeln!(out, "line {line:06} payload").is_ok());
        line += 1;
    }
    out.truncate(len);
    out
}

fn store_with(config: ObservationStoreConfig) -> ObservationStore {
    ObservationStore::new(config).with_scope(ConversationId::new(CONV_A))
}

fn recall_args(reference: &str, extra: &serde_json::Value) -> serde_json::Value {
    let mut args = json!({ "ref": reference });
    if let (Some(base), Some(more)) = (args.as_object_mut(), extra.as_object()) {
        for (key, value) in more {
            base.insert(key.clone(), value.clone());
        }
    }
    args
}

fn call_read_observation(
    tool: &ReadObservationTool,
    reference: &str,
    extra: &serde_json::Value,
) -> Result<serde_json::Value, flm_agent::ToolError> {
    tool.execute_sync(&recall_args(reference, extra))
}

const fn window_of(result: &ReadObservationResult) -> Option<&flm_agent::RecalledWindow> {
    match &result.payload {
        ReadObservationPayload::Window { window } => Some(window),
        ReadObservationPayload::Search { .. } => None,
    }
}

fn parse_result(value: &serde_json::Value) -> serde_json::Result<ReadObservationResult> {
    serde_json::from_value(value.clone())
}

fn dir_is_empty(dir: &Path) -> std::io::Result<bool> {
    Ok(std::fs::read_dir(dir)?.next().is_none())
}

#[test]
fn test_store_round_trips_bytes_with_their_provenance() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(4096);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed");

    let loaded = store.load_in_scope(&reference).expect("load must succeed");
    assert_eq!(loaded.text, body, "full bytes must survive verbatim");
    assert_eq!(
        loaded.provenance,
        network_provenance(),
        "provenance must be stored with the bytes and replayed verbatim"
    );
    assert_eq!(loaded.sha256_hex.len(), 64, "a SHA-256 must be recorded");
    assert_eq!(store.entry_count(), 1);
    assert_eq!(store.total_bytes(), body.len());
}

#[tokio::test]
async fn test_network_provenance_recall_retaints_the_turn_and_is_quarantined() {
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let store = registry
        .observation_store()
        .with_scope(ConversationId::new(CONV_A));
    registry.register_observation_tool(store.clone());

    let body = ascii_body(8192);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed");

    let call = ParsedToolCall {
        id: ToolCallId::new("call_recall_1"),
        name: TOOL_NAME_READ_OBSERVATION.to_owned(),
        arguments: recall_args(reference.as_str(), &json!({ "offset": 0, "length": 512 })),
        arguments_raw: String::new(),
        index: 0,
        was_repaired: false,
    };
    let out = execute_single_hardened(&registry, &call, Decision::Approve, None).await;

    assert!(!out.is_error, "recall must succeed: {}", out.output);
    assert_eq!(
        out.provenance,
        network_provenance(),
        "recall must replay the STORED provenance, never Provenance::Local"
    );
    assert!(
        is_quarantined(&out.output),
        "recalled untrusted bytes must be re-wrapped by quarantine_untrusted_tool_output"
    );

    // This is exactly what `AgentLoop::update_taint_from_execution` does with the output.
    let mut taint = TurnTaint::new();
    if out.provenance.is_untrusted_network() {
        let url = out
            .provenance
            .network_url()
            .expect("network provenance carries its url");
        taint.record_network_access(url);
    }
    assert!(
        taint.has_network_taint(),
        "a recalled network observation must re-arm TurnTaint"
    );
    assert_eq!(taint.untrusted_urls(), &[EVIL_URL.to_owned()][..]);
}

#[test]
fn test_recall_result_exposes_the_provenance_field_the_replay_hook_reads() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(1024);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed");
    let tool = ReadObservationTool::new(store);
    let value = call_read_observation(&tool, reference.as_str(), &json!({}))
        .expect("read_observation must succeed");

    let field = value
        .get(FIELD_PROVENANCE)
        .expect("result must carry the provenance field the replay hook reads");
    assert_eq!(
        field.get("kind").and_then(serde_json::Value::as_str),
        Some("network")
    );
    assert_eq!(
        tool.replayed_provenance(&value),
        Some(network_provenance()),
        "the replay hook must report the stored provenance"
    );
}

#[test]
fn test_malformed_recall_output_fails_closed_to_untrusted() {
    let store = store_with(ObservationStoreConfig::default());
    let tool = ReadObservationTool::new(store);
    let replayed = tool
        .replayed_provenance(&json!({ "ref": CALL_ID }))
        .expect("a missing provenance must still yield a verdict");
    assert!(
        replayed.is_untrusted_network(),
        "an unreadable provenance must fail closed as untrusted, never as Local"
    );
}

#[test]
fn test_recall_is_refused_across_conversations() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(2048);
    let reference = store
        .record(
            &ConversationId::new(CONV_B),
            &ToolCallId::new(CALL_ID),
            &body,
            Provenance::Local,
        )
        .expect("record must succeed");

    // The store handle is scoped to CONV_A; the observation belongs to CONV_B.
    let direct = store.load_in_scope(&reference);
    assert!(
        matches!(direct, Err(ObservationError::CrossConversation { .. })),
        "cross-conversation recall must be refused, got {direct:?}"
    );

    let tool = ReadObservationTool::new(store);
    let tool_err = tool
        .execute_sync(&recall_args(reference.as_str(), &json!({})))
        .expect_err("the tool must refuse a cross-conversation recall");
    assert!(
        tool_err.is_permission_denied(),
        "cross-conversation recall must surface as a permission denial, got {tool_err:?}"
    );
}

#[test]
fn test_anonymous_mode_writes_zero_bytes_to_disk() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = store_with(ObservationStoreConfig {
        mode: SessionExecutionMode::Anonymous,
        spill_root: Some(temp.path().to_path_buf()),
        ..ObservationStoreConfig::default()
    });
    assert!(
        store.config().persistence_root().is_none(),
        "anonymous mode must refuse to name a persistence root"
    );

    let body = ascii_body(64 * 1024);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed in RAM");
    let loaded = store.load_in_scope(&reference).expect("load must succeed");
    assert_eq!(loaded.text, body);

    assert!(
        dir_is_empty(temp.path()).expect("temp dir must be readable"),
        "SessionExecutionMode::Anonymous must leave the spill dir untouched: {:?}",
        std::fs::read_dir(temp.path())
            .expect("readable")
            .flatten()
            .map(|e| e.path())
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_persistent_mode_spills_and_refuses_a_corrupted_body() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = store_with(ObservationStoreConfig {
        mode: SessionExecutionMode::Standard,
        spill_root: Some(temp.path().to_path_buf()),
        ..ObservationStoreConfig::default()
    });
    let body = ascii_body(4096);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed");
    assert!(
        !dir_is_empty(temp.path()).expect("temp dir must be readable"),
        "a non-anonymous session must spill the body to disk"
    );
    assert_eq!(
        store
            .load_in_scope(&reference)
            .expect("clean load must succeed")
            .text,
        body
    );

    let spilled: Vec<std::path::PathBuf> = walk_files(temp.path()).expect("readable dir");
    assert_eq!(spilled.len(), 1, "exactly one spill file expected");
    let victim = spilled.first().expect("one spill file");
    std::fs::write(victim, "totally different bytes").expect("corrupt the spill file");

    let corrupted = store.load_in_scope(&reference);
    assert!(
        matches!(corrupted, Err(ObservationError::IntegrityMismatch { .. })),
        "a mutated spill file must be refused, not served: {corrupted:?}"
    );
}

fn walk_files(dir: &Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    let mut found = Vec::new();
    let entries = std::fs::read_dir(dir)?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(walk_files(&path)?);
        } else {
            found.push(path);
        }
    }
    Ok(found)
}

#[test]
fn test_entry_cap_refuses_an_oversized_observation() {
    let store = store_with(ObservationStoreConfig {
        max_entry_bytes: 1024,
        ..ObservationStoreConfig::default()
    });
    let err = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &ascii_body(4096),
            Provenance::Local,
        )
        .expect_err("an observation above the per-entry cap must be refused");
    assert!(matches!(err, ObservationError::EntryTooLarge { .. }));
}

#[test]
fn test_eviction_respects_the_total_bytes_ceiling() {
    const CEILING: usize = 8 * 1024;
    const ENTRY: usize = 2 * 1024;
    let store = store_with(ObservationStoreConfig {
        max_total_bytes: CEILING,
        ..ObservationStoreConfig::default()
    });

    let mut references = Vec::new();
    for idx in 0..16_usize {
        let reference = store
            .record(
                &ConversationId::new(CONV_A),
                &ToolCallId::new(format!("call_{idx}")),
                &ascii_body(ENTRY),
                Provenance::Local,
            )
            .expect("record must succeed");
        references.push(reference);
        assert!(
            store.total_bytes() <= CEILING,
            "store grew to {} bytes, past the {CEILING} byte ceiling",
            store.total_bytes()
        );
    }
    assert_eq!(store.entry_count(), CEILING.div_euclid(ENTRY));

    let newest = references.last().expect("at least one reference");
    assert!(
        store.load_in_scope(newest).is_ok(),
        "the most recent observation must survive eviction"
    );
    let oldest = references.first().expect("at least one reference");
    assert!(
        matches!(
            store.load_in_scope(oldest),
            Err(ObservationError::NotFound { .. })
        ),
        "the least recently used observation must have been evicted"
    );
}

#[test]
fn test_expired_observation_is_refused_loudly() {
    let store = store_with(ObservationStoreConfig {
        ttl_ms: 1,
        ..ObservationStoreConfig::default()
    });
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &ascii_body(1024),
            Provenance::Local,
        )
        .expect("record must succeed");
    std::thread::sleep(Duration::from_millis(25));

    let expired = store.load_in_scope(&reference);
    assert!(
        matches!(expired, Err(ObservationError::Expired { .. })),
        "an observation past its ttl must be refused, not served: {expired:?}"
    );
    assert_eq!(store.entry_count(), 0, "the expired entry must be dropped");
    assert_eq!(store.total_bytes(), 0);
}

#[test]
fn test_arbitrary_offsets_never_split_a_code_point() {
    let store = store_with(ObservationStoreConfig::default());
    let body = "é☃🜁 mixed ascii and multibyte 🜂☃é".repeat(32);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            Provenance::Local,
        )
        .expect("record must succeed");
    let tool = ReadObservationTool::new(store);

    for offset in 0..=body.len() + 4 {
        for length in [0_usize, 1, 3, 7, 64] {
            let value = call_read_observation(
                &tool,
                reference.as_str(),
                &json!({ "offset": offset, "length": length }),
            )
            .expect("read_observation must succeed");
            let result = parse_result(&value).expect("result must deserialize");
            let window = window_of(&result).expect("expected a window payload");
            assert!(
                body.is_char_boundary(window.offset),
                "returned offset {} is not a character boundary",
                window.offset
            );
            assert!(
                window.offset <= offset.min(body.len()),
                "returned offset {} must not run past the requested {offset}",
                window.offset
            );
            assert!(
                body.contains(window.text.as_str()) || window.text.is_empty(),
                "window at offset {} is not a verbatim slice of the observation",
                window.offset
            );
            assert_eq!(window.total_bytes, body.len());
        }
    }
}

#[test]
fn test_oversized_length_is_itself_truncated() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(256 * 1024);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            Provenance::Local,
        )
        .expect("record must succeed");
    let tool = ReadObservationTool::new(store);

    let value = call_read_observation(
        &tool,
        reference.as_str(),
        &json!({ "offset": 0, "length": usize::from(u16::MAX) * 64 }),
    )
    .expect("read_observation must succeed");
    let result = parse_result(&value).expect("result must deserialize");
    let window = window_of(&result).expect("expected a window payload");
    assert!(
        window.truncated,
        "a recall larger than the window policy must report truncation"
    );
    assert!(
        window.length <= OBSERVATION_MAX_WINDOW_BYTES + 64,
        "recall returned {} bytes, past the {OBSERVATION_MAX_WINDOW_BYTES} byte window policy",
        window.length
    );
    assert_eq!(window.total_bytes, body.len());
}

#[test]
fn test_pattern_search_returns_capped_windows_with_offsets() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(64 * 1024);
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            Provenance::Local,
        )
        .expect("record must succeed");
    let tool = ReadObservationTool::new(store);

    let value = call_read_observation(
        &tool,
        reference.as_str(),
        &json!({ "pattern": r"line 0000\d\d payload" }),
    )
    .expect("read_observation must succeed");
    let result = parse_result(&value).expect("result must deserialize");
    let ReadObservationPayload::Search { search } = &result.payload else {
        panic!("expected a search payload");
    };
    assert!(!search.matches.is_empty(), "pattern must match the body");
    assert!(
        search.matches.len() <= OBSERVATION_MAX_PATTERN_MATCHES,
        "match count must be capped"
    );
    assert!(search.truncated_matches, "further matches must be reported");
    for found in &search.matches {
        assert!(
            body.get(found.offset..)
                .is_some_and(|tail| tail.starts_with(found.text.as_str())),
            "match window at offset {} must be a verbatim slice",
            found.offset
        );
    }
}

#[test]
fn test_recall_rejects_mixing_paging_and_pattern() {
    let store = store_with(ObservationStoreConfig::default());
    let reference = store
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &ascii_body(1024),
            Provenance::Local,
        )
        .expect("record must succeed");
    let tool = ReadObservationTool::new(store);

    let err = tool
        .execute_sync(&recall_args(
            reference.as_str(),
            &json!({ "offset": 0, "pattern": "line" }),
        ))
        .expect_err("mixing paging and search must be refused");
    assert!(
        matches!(err, flm_agent::ToolError::InvalidArgs { .. }),
        "got {err:?}"
    );
}

#[test]
fn test_unknown_and_malformed_refs_fail_loudly() {
    let store = store_with(ObservationStoreConfig::default());
    let tool = ReadObservationTool::new(store);

    let missing = tool
        .execute_sync(&recall_args("call_absent", &json!({})))
        .expect_err("an unknown handle must be refused");
    assert!(matches!(missing, flm_agent::ToolError::NotFound { .. }));

    let traversal = ObservationRef::parse("../../etc/passwd");
    assert!(
        matches!(traversal, Err(ObservationError::MalformedRef { .. })),
        "a path-traversal handle must be refused: {traversal:?}"
    );
}

#[test]
fn test_elided_marker_names_the_recall_verb_and_round_trips_with_provenance() {
    let store = store_with(ObservationStoreConfig::default());
    let body = ascii_body(16 * 1024);
    let call = ToolCallId::new(CALL_ID);
    store
        .record(
            &ConversationId::new(CONV_A),
            &call,
            &body,
            network_provenance(),
        )
        .expect("record must succeed");

    // This is precisely what `ContextPlanner` writes into the transcript when it elides a result.
    let marker = render_tool_result_elided_marker(&call, body.len());
    assert!(
        marker.contains(TOOL_NAME_READ_OBSERVATION),
        "the elision marker must name the recall verb: {marker}"
    );
    assert!(
        marker.contains(CALL_ID),
        "the elision marker must name the handle: {marker}"
    );

    let reference = parse_elided_marker_ref(&marker).expect("marker must name a valid handle");
    let tool = ReadObservationTool::new(store);
    let value = call_read_observation(&tool, reference.as_str(), &json!({ "offset": 0 }))
        .expect("read_observation must succeed");
    let result = parse_result(&value).expect("result must deserialize");

    assert_eq!(
        result.provenance,
        network_provenance(),
        "an elided-then-recalled result must keep its original provenance"
    );
    let window = window_of(&result).expect("expected a window payload");
    assert!(
        body.starts_with(window.text.as_str()),
        "the recalled window must be the head of the elided output"
    );
    assert_eq!(window.total_bytes, body.len());
}

#[test]
fn test_planner_elision_round_trips_through_recall_with_provenance() {
    use flm_agent::{
        CharTokenEstimator, ContentPart, ContextBudgetConfig, ContextPlanner, Message, MessageId,
        MessageMeta, Role,
    };

    let store = store_with(ObservationStoreConfig::default());
    let call = ToolCallId::new("call_1");
    let body = ascii_body(1600);
    store
        .record(
            &ConversationId::new(CONV_A),
            &call,
            &body,
            network_provenance(),
        )
        .expect("the executor records the full output before truncation");

    let message = |role: Role, id: &str, content: Vec<ContentPart>| Message {
        id: MessageId::new(id),
        role,
        content,
        meta: MessageMeta::default(),
    };
    let messages = vec![
        message(
            Role::System,
            "sys",
            vec![ContentPart::Text("System".into())],
        ),
        message(
            Role::User,
            "u1",
            vec![ContentPart::Text("Run query".into())],
        ),
        message(
            Role::Tool,
            "tool_res_1",
            vec![ContentPart::ToolResult {
                id: call,
                output: body.clone(),
                is_error: false,
            }],
        ),
        message(
            Role::User,
            "u2",
            vec![ContentPart::Text("Latest user message".into())],
        ),
    ];

    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(300, 150, 30),
        std::sync::Arc::new(CharTokenEstimator),
    );
    let (compacted, event) = planner
        .plan_and_compact(&messages, &[])
        .expect("compaction must succeed");
    assert!(event.is_some(), "the oversized history must be compacted");

    let tool_msg = compacted
        .iter()
        .find(|m| m.id.as_str() == "tool_res_1")
        .expect("the tool message survives compaction");
    let ContentPart::ToolResult { output, .. } = tool_msg
        .content
        .first()
        .expect("the tool message has a result part")
    else {
        panic!("expected a tool result part");
    };
    assert!(
        output.contains(TOOL_NAME_READ_OBSERVATION),
        "the elision marker must name the recall verb: {output}"
    );

    let reference = parse_elided_marker_ref(output).expect("the marker must name a valid handle");
    let tool = ReadObservationTool::new(store);
    let raw_val = call_read_observation(&tool, reference.as_str(), &json!({ "offset": 0 }))
        .expect("read_observation must succeed");
    let result = parse_result(&raw_val).expect("result must deserialize");
    assert_eq!(
        result.provenance,
        network_provenance(),
        "an elided-then-recalled result must keep its original provenance"
    );
    assert!(
        body.starts_with(
            window_of(&result)
                .expect("expected a window payload")
                .text
                .as_str()
        ),
        "the recalled window must be the head of the elided output"
    );
}

#[test]
fn test_builtin_registry_registers_read_observation_as_read_local() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let tool = registry
        .get(&ToolName::new(TOOL_NAME_READ_OBSERVATION))
        .expect("with_builtins must register read_observation");
    assert_eq!(
        tool.permission(),
        Permission::ReadLocal,
        "read_observation reads app-owned state and must not be Pure"
    );
    assert!(
        !tool.spec().description.is_empty(),
        "the description must be populated"
    );
}

/// Regression: `AgentLoop::with_conversation_id` must re-bind the observation store's recall
/// scope.
///
/// Hardened execution captures observations under the *active* conversation, but the recall
/// tool reads from the store handle's own scope. When the loop learned its conversation
/// without re-binding that handle, capture wrote to `(conv_alpha, call_7)` while recall looked
/// under the default scope — so every reference dangled and every truncation marker
/// advertising `read_observation` was a promise the agent could not keep.
#[test]
fn test_agent_loop_conversation_id_binds_recall_scope() {
    let agent = AgentLoop::new(workspace_support::with_test_workspace(
        ToolRegistry::with_builtins(Policy::default_desktop()),
    ))
    .with_conversation_id(ConversationId::new(CONV_A));

    assert_eq!(
        agent.registry().observation_store().scope(),
        &ConversationId::new(CONV_A),
        "the loop's conversation must become the store's recall scope"
    );

    let body = ascii_body(4096);
    let reference = agent
        .registry()
        .observation_store()
        .record(
            &ConversationId::new(CONV_A),
            &ToolCallId::new(CALL_ID),
            &body,
            network_provenance(),
        )
        .expect("record must succeed");

    let tool = agent
        .registry()
        .get(&ToolName::new(TOOL_NAME_READ_OBSERVATION))
        .expect("read_observation must be registered");
    let recalled = tool
        .execute_sync(&recall_args(
            reference.as_str(),
            &json!({ "offset": 0, "length": 512 }),
        ))
        .expect("recall must resolve once the scope is bound to the capturing conversation");

    let result = parse_result(&recalled).expect("result must deserialize");
    assert!(
        body.starts_with(
            window_of(&result)
                .expect("expected a window payload")
                .text
                .as_str()
        ),
        "recall must return the bytes captured under the bound conversation"
    );

    // Binding a scope must not become a way to reach another conversation's bytes: a second
    // loop sharing the same store, bound to CONV_B, still cannot resolve CONV_A's reference.
    let mut beta_registry = ToolRegistry::with_builtins(Policy::default_desktop());
    beta_registry.register_observation_tool(agent.registry().observation_store().clone());
    let beta = AgentLoop::new(workspace_support::with_test_workspace(beta_registry))
        .with_conversation_id(ConversationId::new(CONV_B));
    let beta_tool = beta
        .registry()
        .get(&ToolName::new(TOOL_NAME_READ_OBSERVATION))
        .expect("read_observation must be registered");

    beta_tool
        .execute_sync(&recall_args(reference.as_str(), &json!({})))
        .expect_err("a loop bound to another conversation must not resolve this reference");
}

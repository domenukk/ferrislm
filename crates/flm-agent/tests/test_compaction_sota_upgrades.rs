// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R integration tests for SOTA context compaction upgrades:
//! 1. Multi-byte UTF-8 boundary safety in `truncate_preview`.
//! 2. Empty `BookmarkStore` allows Stage-1 (reasoning strip) & Stage-2 (observation masking)
//!    early return without forcing Stage-3 turn eviction.
//! 3. Multi-part batched `Role::Tool` masking + two-pass protection of recalled `memory_*`,
//!    `read_skill`, and `mcp__*` outputs ahead of disposable shell/file outputs.
//! 4. Stage-3 epoch hysteresis (`75%` low watermark outside `preserved_recent_turns`) preventing
//!    turn-by-turn compaction thrashing and KV prefix cache misses.
//! 5. Anchored iterative `summarise.tmpl.md` prompt, exact evicted-slice summarization,
//!    head+tail tool result excerpts preserving trailing errors, and post-graft budget clamping.
//! 6. `apply_patch` V4A + unified-diff artifact extraction, latest `call_ref` tracking, and
//!    mutation-priority retention over plain reads.
//! 7. Tag-safe deterministic summary roll-off (no orphan `</compacted_untrusted_summary>`).
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_agent::{
    BookmarkStore, CharTokenEstimator, ContentPart, ContextBudgetConfig, ContextPlanner, Message,
    MessageId, MessageMeta, Role, ToolCallId, ToolSpec,
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    names::{SUMMARY_MESSAGE_PREFIX, TOOL_RESULT_ELIDED_PREFIX},
    quarantine::{TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE, TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN},
    types::TokenCount,
};

fn msg(id: &str, role: Role, content: Vec<ContentPart>) -> Message {
    Message {
        id: MessageId::new(id),
        role,
        content,
        meta: MessageMeta::default(),
    }
}

fn text_msg(id: &str, role: Role, text: &str) -> Message {
    msg(id, role, vec![ContentPart::Text(text.to_owned())])
}

#[derive(Debug)]
struct CaptureSummariserBackend {
    caps: BackendCaps,
    response: String,
    captured_prompts: Mutex<Vec<String>>,
}

impl CaptureSummariserBackend {
    fn new(max_ctx: u32, response: String) -> Self {
        Self {
            caps: BackendCaps {
                max_context_length: TokenCount::new(max_ctx),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::Remote,
            },
            response,
            captured_prompts: Mutex::new(Vec::new()),
        }
    }

    fn prompts(&self) -> Vec<String> {
        self.captured_prompts
            .lock()
            .expect("lock captured_prompts")
            .clone()
    }
}

#[derive(Debug)]
struct OneShotHandle(Option<String>);

impl GenerationHandle for OneShotHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let item = self
            .0
            .take()
            .map(|s| TokenEvent::content_with_token_id(s, Some(1)));
        Box::pin(async move { item })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for CaptureSummariserBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let mut combined = String::new();
        for m in &req.messages {
            for part in &m.content {
                if let ContentPart::Text(t) = part {
                    combined.push_str(t);
                }
            }
        }
        self.captured_prompts
            .lock()
            .expect("lock captured_prompts")
            .push(combined);
        let reply = self.response.clone();
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(OneShotHandle(Some(reply)));
            Ok(handle)
        })
    }
}

#[test]
fn empty_bookmark_store_allows_stage2_observation_masking_without_evicting_turns() {
    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(380, 100, 20), // available = 260 (requires masking BOTH shell outputs)
        Arc::new(CharTokenEstimator),
    );
    let empty_bookmarks = BookmarkStore::new();
    let messages = vec![
        text_msg("sys", Role::System, "System instructions."),
        text_msg("u1", Role::User, "Inspect src/alpha.rs and run tests."),
        msg(
            "a1_calls",
            Role::Assistant,
            vec![
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_mem"),
                    name: "memory_get".to_owned(),
                    arguments: r#"{"topic":"arch"}"#.to_owned(),
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_shell_1"),
                    name: "shell".to_owned(),
                    arguments: r#"{"cmd":"cargo test"}"#.to_owned(),
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_shell_2"),
                    name: "shell".to_owned(),
                    arguments: r#"{"cmd":"cargo check"}"#.to_owned(),
                },
            ],
        ),
        // Single batched Role::Tool message holding 3 parallel tool results!
        msg(
            "t1_batch",
            Role::Tool,
            vec![
                ContentPart::ToolResult {
                    id: ToolCallId::new("call_mem"),
                    output: "MEMORY_CRITICAL_INVARIANT: never drop KV pages before sync."
                        .to_owned(),
                    is_error: false,
                },
                ContentPart::ToolResult {
                    id: ToolCallId::new("call_shell_1"),
                    output: "Compiling crate_a v0.1.0\n".repeat(25),
                    is_error: false,
                },
                ContentPart::ToolResult {
                    id: ToolCallId::new("call_shell_2"),
                    output: "Checking crate_b v0.1.0\n".repeat(25),
                    is_error: false,
                },
            ],
        ),
        text_msg("a1_done", Role::Assistant, "Looked at both runs."),
        text_msg("u2", Role::User, "Now fix the warning."),
    ];

    let (compacted, event_opt) = planner
        .plan_and_compact_with_bookmarks(&messages, &[], Some(&empty_bookmarks))
        .expect("compaction succeeds");
    let event = event_opt.expect("compaction event emitted");

    assert_eq!(
        event.evicted_turns, 0,
        "empty BookmarkStore must allow Stage-2 masking without evicting turns"
    );
    assert!(
        event.after_tokens <= 260,
        "after_tokens {} must fit available 260",
        event.after_tokens
    );
    let batch_msg = compacted
        .iter()
        .find(|m| m.id.as_str() == "t1_batch")
        .expect("t1_batch retained");
    let mut mem_kept = false;
    let mut shell_elided_count = 0usize;
    for part in &batch_msg.content {
        if let ContentPart::ToolResult { id, output, .. } = part {
            if id.as_str() == "call_mem" {
                mem_kept = output.contains("MEMORY_CRITICAL_INVARIANT");
            } else if output.starts_with(TOOL_RESULT_ELIDED_PREFIX) {
                shell_elided_count += 1;
            }
        }
    }
    assert!(
        mem_kept,
        "Pass 1 of observation masking must spare memory_get recall output"
    );
    assert_eq!(
        shell_elided_count, 2,
        "both batched shell outputs inside the same Role::Tool message must be maskable"
    );
}

#[test]
fn multibyte_utf8_summary_preview_never_panics_and_apply_patch_paths_preserved() {
    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(260, 40, 20), // available = 200
        Arc::new(CharTokenEstimator),
    );
    let bookmarks = BookmarkStore::new();
    // Place multi-byte UTF-8 glyphs ('—', '→', '🦀', CJK) right across byte offset 160.
    let utf8_heavy = format!(
        "{}——→🦀日本語テスト{}",
        "a".repeat(145),
        " summary continuation".repeat(8)
    );
    let patch_args = serde_json::json!({
        "patch": "*** Begin Patch\n*** Update File: crates/flm-agent/src/foo.rs\n@@ -1 +1 @@\n-old\n+new\n*** Add File: crates/flm-agent/src/bar.rs\n+pub fn hi() {}\n*** End Patch"
    })
    .to_string();
    let unified_args = serde_json::json!({
        "patch": "--- a/crates/flm-chat/src/baz.rs\n+++ b/crates/flm-chat/src/baz.rs\n@@ -1 +1 @@\n-1\n+2\n"
    })
    .to_string();

    let mut messages = vec![
        text_msg("sys", Role::System, "Sys"),
        text_msg("u1", Role::User, &utf8_heavy),
        msg(
            "a1",
            Role::Assistant,
            vec![
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_read_old"),
                    name: "read_file".to_owned(),
                    arguments: r#"{"path":"crates/flm-agent/src/foo.rs"}"#.to_owned(),
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_read_new"),
                    name: "read_file".to_owned(),
                    arguments: r#"{"path":"crates/flm-agent/src/foo.rs"}"#.to_owned(),
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_v4a"),
                    name: "apply_patch".to_owned(),
                    arguments: patch_args,
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_udiff"),
                    name: "apply_patch".to_owned(),
                    arguments: unified_args,
                },
            ],
        ),
        text_msg("a1_txt", Role::Assistant, &utf8_heavy),
        text_msg("u2", Role::User, "Turn 2 question"),
        text_msg("a2", Role::Assistant, "Turn 2 reply"),
        text_msg("u3", Role::User, "Turn 3 latest"),
    ];

    let event = planner.force_compact(&mut messages, &[], &bookmarks);
    assert_ne!(event.summary_preview, "");

    let sum_text = messages
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        .and_then(|m| match m.content.first() {
            Some(ContentPart::Text(t)) => Some(t.as_str()),
            _ => None,
        })
        .expect("summary node present");
    assert!(sum_text.contains("crates/flm-agent/src/foo.rs"));
    assert!(sum_text.contains("crates/flm-agent/src/bar.rs"));
    assert!(sum_text.contains("crates/flm-chat/src/baz.rs"));
    assert!(
        sum_text.contains("ref=\"call_read_new\""),
        "repeated read_file on same path must update call_ref to latest ToolCallId"
    );
    assert!(
        !sum_text.contains("ref=\"call_read_old\""),
        "stale read_file call_ref must be superseded"
    );
}

#[tokio::test]
async fn anchored_llm_summary_preserves_trailing_errors_and_enforces_post_graft_budget() {
    let available = 420u32;
    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(520, 80, 20), // available = 420
        Arc::new(CharTokenEstimator),
    );
    // Return an intentionally huge 4,000-char (~1,000 token) multi-byte UTF-8 LLM summary
    // to prove post-graft budget clamping keeps total tokens <= available without panicking.
    let oversized_summary = format!(
        "## Intent\nKeep kernel safe — zero NaNs.\n## Decisions\n{}",
        "Verified detail — → 🦀 ".repeat(180)
    );
    let backend = Arc::new(CaptureSummariserBackend::new(16_384, oversized_summary));

    let long_build_log = format!(
        "Compiling proc-macro2 v1.0.107\n{}FINAL_TAIL_ERROR: assertion failed at attention.rs:42",
        "   Compiling dep v0.1.0\n".repeat(40)
    );
    let messages = vec![
        text_msg("sys", Role::System, "System rule."),
        text_msg("u1", Role::User, "Fix the KDA NaN bug in attention.rs."),
        msg(
            "a1_call",
            Role::Assistant,
            vec![
                ContentPart::ToolCall {
                    id: ToolCallId::new("c_edit"),
                    name: "edit_file".to_owned(),
                    arguments: r#"{"path":"crates/flm-engine/src/attention.rs"}"#.to_owned(),
                },
                ContentPart::ToolCall {
                    id: ToolCallId::new("c_sh"),
                    name: "shell".to_owned(),
                    arguments: r#"{"cmd":"cargo test"}"#.to_owned(),
                },
            ],
        ),
        msg(
            "t1_res",
            Role::Tool,
            vec![ContentPart::ToolResult {
                id: ToolCallId::new("c_sh"),
                output: long_build_log,
                is_error: true,
            }],
        ),
        text_msg(
            "a1",
            Role::Assistant,
            &"Investigated build log. ".repeat(25),
        ),
        text_msg("u2", Role::User, &"Follow-up question two. ".repeat(20)),
        text_msg("a2", Role::Assistant, &"Reply two details. ".repeat(20)),
        text_msg("u3", Role::User, "Recent turn three."),
        text_msg("a3", Role::Assistant, "Recent answer three."),
        text_msg("u4", Role::User, "Latest active question."),
    ];
    let tools = vec![ToolSpec::new(
        "shell".into(),
        "Run shell",
        serde_json::json!({"type": "object"}),
    )];

    let (compacted, ev_opt) = planner
        .plan_and_compact_with_backend(&messages, &tools, None, Some(backend.as_ref()))
        .await
        .expect("compaction succeeds");
    let ev = ev_opt.expect("compaction ran");
    assert!(
        ev.evicted_turns >= 1,
        "must enter Stage-3 eviction and invoke LLM summarizer"
    );
    assert!(
        ev.after_tokens <= available,
        "post-graft after_tokens ({}) must NOT overflow available ({available})",
        ev.after_tokens
    );

    let prompts = backend.prompts();
    assert_eq!(prompts.len(), 1, "single LLM summary call expected");
    let sent_prompt = &prompts[0];
    // Verify anchored 5-section template headings are present.
    assert!(sent_prompt.contains("## Intent"));
    assert!(sent_prompt.contains("## Decisions"));
    assert!(sent_prompt.contains("## Artifacts"));
    assert!(sent_prompt.contains("## Verification"));
    assert!(sent_prompt.contains("## Next"));
    // Verify head+tail excerpt kept BOTH the header and trailing test error!
    assert!(
        sent_prompt.contains("Compiling proc-macro2"),
        "head of tool output must be present"
    );
    assert!(
        sent_prompt.contains("FINAL_TAIL_ERROR: assertion failed at attention.rs:42"),
        "tail error beyond byte 160 must survive head+tail excerpting"
    );
    // Verify still-verbatim tail turns were NOT duplicated into the summarizer prompt.
    assert!(
        !sent_prompt.contains("Latest active question."),
        "surviving verbatim tail turn must not be duplicated into summarizer input"
    );

    // Structural anchor (<preserved_workspace_files>) must remain intact even after prose clamp.
    let sum_text = compacted
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        .and_then(|m| match m.content.first() {
            Some(ContentPart::Text(t)) => Some(t.as_str()),
            _ => None,
        })
        .expect("summary node present");
    assert!(
        sum_text.contains("crates/flm-engine/src/attention.rs"),
        "deterministic file anchor must survive post-graft prose trimming"
    );
}

#[test]
fn stage3_hysteresis_opens_headroom_and_untrusted_rolloff_keeps_balanced_tags() {
    let available = 800u32;
    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(900, 80, 20), // available = 800; 75% target = 600
        Arc::new(CharTokenEstimator),
    );
    let mut messages = vec![text_msg("sys", Role::System, "Sys")];
    for i in 1..=14 {
        messages.push(text_msg(
            &format!("u{i}"),
            Role::User,
            &format!("Turn {i} user work item with context payload."),
        ));
        messages.push(msg(
            &format!("t{i}"),
            Role::Tool,
            vec![ContentPart::ToolResult {
                id: ToolCallId::new(format!("c{i}")),
                output: format!(
                    "<untrusted_tool_output>\npayload {i} {}\n</untrusted_tool_output>",
                    "x".repeat(40)
                ),
                is_error: false,
            }],
        ));
        messages.push(text_msg(
            &format!("a{i}"),
            Role::Assistant,
            &format!("Turn {i} assistant progress summary with detailed rationale."),
        ));
    }
    messages.push(text_msg("u_last_1", Role::User, "Penultimate question."));
    messages.push(text_msg("a_last_1", Role::Assistant, "Penultimate reply."));
    messages.push(text_msg("u_last_2", Role::User, "Latest question."));

    let (compacted, ev_opt) = planner
        .plan_and_compact(&messages, &[])
        .expect("compaction succeeds");
    let ev = ev_opt.expect("compaction event emitted");
    assert!(ev.evicted_turns >= 2);
    let target_75 = (available * 75).div_euclid(100);
    assert!(
        ev.after_tokens <= target_75,
        "hysteresis must drain turns outside protected tail down to <=75% ({target_75}), got {}",
        ev.after_tokens
    );

    let sum_text = compacted
        .iter()
        .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
        .and_then(|m| match m.content.first() {
            Some(ContentPart::Text(t)) => Some(t.as_str()),
            _ => None,
        })
        .expect("summary node present");
    let open_cnt = sum_text
        .matches(TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN)
        .count();
    let close_cnt = sum_text
        .matches(TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE)
        .count();
    assert_eq!(
        open_cnt, close_cnt,
        "untrusted summary XML tags must remain strictly balanced after roll-off"
    );
}

// verification-level: V5
//! Integration tests for L42 shared agent usability features:
//! - Draft-preserving prompt history navigator (`PromptHistoryState`, `L42.1`)
//! - Human prompt anchoring & trajectory step digest (`trajectory_view`, `L42.11`)
//! - Enriched `ChatEvent::ContextCompacted` & ANSI box formatting (`L42.8`)
//! - Slash commands `/bookmark`, `/prompts`, and salience-preserving `/compact` (`L42.6`, `L42.8`, `L42.12`)
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    Message, MessageMeta, Role, TokenCount,
};
use flm_chat::{
    COLLAPSE_TOOL_STEPS_THRESHOLD, ChatApp, ChatConfig, ChatEvent, MAX_PROMPT_ANCHOR_SNIPPET_CHARS,
    PromptHistoryState, SlashCommandOutcome, TrajectoryStepSummary, compute_turn_trajectory_digest,
    format_cli_compaction_box, format_prompts_table, is_cursor_at_first_line,
    is_cursor_at_last_line, list_human_prompt_anchors,
    tree::{ConversationTree, MessageNode},
    types::{
        BranchId, ConversationId, INITIAL_ROOT_BRANCH_ID, MessageId, PresetId, ToolCallId, ToolName,
    },
};
use tempfile::tempdir;

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock backend does not generate".to_owned()) })
    }
}

#[test]
fn test_prompt_history_draft_preservation() {
    let mut history = PromptHistoryState::new();
    assert!(history.is_at_live_draft());
    assert_eq!(history.cursor(), 0);

    history.record_submission("first submitted prompt");
    history.record_submission("second submitted prompt");
    history.record_submission("second submitted prompt");
    assert_eq!(history.entries().len(), 2);
    assert!(history.is_at_live_draft());

    let unsubmitted_draft = "refactor KDA attention kernel to avoid bank conflicts";

    let step_up_1 = history.navigate_up(unsubmitted_draft, true);
    assert_eq!(step_up_1.as_deref(), Some("second submitted prompt"));
    assert_eq!(history.saved_draft(), unsubmitted_draft);
    assert!(!history.is_at_live_draft());

    let step_up_2 = history.navigate_up("second submitted prompt", true);
    assert_eq!(step_up_2.as_deref(), Some("first submitted prompt"));
    assert_eq!(history.cursor(), 0);

    assert_eq!(history.navigate_up("first submitted prompt", true), None);

    let step_down_1 = history.navigate_down("first submitted prompt", true);
    assert_eq!(step_down_1.as_deref(), Some("second submitted prompt"));

    let step_down_2 = history.navigate_down("second submitted prompt", true);
    assert_eq!(step_down_2.as_deref(), Some(unsubmitted_draft));
    assert!(history.is_at_live_draft());

    let multiline_draft = "line one of draft\nline two of draft\nline three";
    assert!(!is_cursor_at_first_line(multiline_draft, 20));
    assert!(!is_cursor_at_last_line(multiline_draft, 20));
    assert_eq!(history.navigate_up(multiline_draft, false), None);

    assert!(is_cursor_at_first_line(multiline_draft, 5));
    assert_eq!(
        history.navigate_up(multiline_draft, true).as_deref(),
        Some("second submitted prompt")
    );

    assert_eq!(history.navigate_down("line1\nline2", false), None);

    history.on_user_edit("edited historical prompt text");
    assert!(history.is_at_live_draft());
    assert_eq!(history.saved_draft(), "edited historical prompt text");
}

fn verify_trajectory_digest_collapsing() -> Result<(), Box<dyn Error>> {
    let short_steps = vec![
        TrajectoryStepSummary {
            tool_call_id: "call_1".to_owned(),
            tool_name: "fs_read".to_owned(),
            duration_ms: 120,
            is_error: false,
            is_bookmarked: false,
            preview: "file contents".to_owned(),
        },
        TrajectoryStepSummary {
            tool_call_id: "call_2".to_owned(),
            tool_name: "grep".to_owned(),
            duration_ms: 80,
            is_error: false,
            is_bookmarked: false,
            preview: "2 matches".to_owned(),
        },
    ];
    let short_digest = compute_turn_trajectory_digest(&short_steps);
    assert_eq!(short_digest.total_steps, 2);
    assert!(!short_digest.should_collapse);
    assert_eq!(short_digest.surfaced_steps.len(), 0);

    let long_steps = vec![
        TrajectoryStepSummary {
            tool_call_id: "call_1".to_owned(),
            tool_name: "fs_read".to_owned(),
            duration_ms: 100,
            is_error: false,
            is_bookmarked: false,
            preview: "ok 1".to_owned(),
        },
        TrajectoryStepSummary {
            tool_call_id: "call_2".to_owned(),
            tool_name: "fs_read".to_owned(),
            duration_ms: 150,
            is_error: true,
            is_bookmarked: false,
            preview: "ENOENT: missing file".to_owned(),
        },
        TrajectoryStepSummary {
            tool_call_id: "call_3".to_owned(),
            tool_name: "shell".to_owned(),
            duration_ms: 500,
            is_error: false,
            is_bookmarked: true,
            preview: "benchmark baseline: 42 tok/s".to_owned(),
        },
        TrajectoryStepSummary {
            tool_call_id: "call_4".to_owned(),
            tool_name: "fs_read".to_owned(),
            duration_ms: 90,
            is_error: false,
            is_bookmarked: false,
            preview: "ok 4".to_owned(),
        },
    ];
    assert!(long_steps.len() > COLLAPSE_TOOL_STEPS_THRESHOLD);
    let digest = compute_turn_trajectory_digest(&long_steps);
    assert_eq!(digest.total_steps, 4);
    assert_eq!(digest.total_duration_ms, 840);
    assert!(digest.should_collapse);
    assert_eq!(digest.tool_counts.get("fs_read"), Some(&3));
    assert_eq!(digest.tool_counts.get("shell"), Some(&1));
    assert_eq!(digest.surfaced_steps.len(), 2);
    let step_0 = digest.surfaced_steps.first().ok_or("missing surfaced 0")?;
    let step_1 = digest.surfaced_steps.get(1).ok_or("missing surfaced 1")?;
    assert_eq!(step_0.tool_call_id, "call_2");
    assert_eq!(step_1.tool_call_id, "call_3");
    assert!(digest.format_summary_line().contains("4 tool steps"));
    Ok(())
}

fn verify_human_prompt_anchors_and_table() -> Result<(), Box<dyn Error>> {
    let conv_id = ConversationId::new("conv_test_anchors");
    let mut tree = ConversationTree::new(conv_id, PresetId::assistant());

    let long_first_prompt = "This is a very long first user prompt that exceeds eighty characters in length so that we can verify snippet truncation works properly.";
    let u1_id = tree.append_user_message(long_first_prompt.to_owned(), vec![])?;
    let a1_id = tree.append_assistant_placeholder(Some("mock".to_owned()))?;
    assert_ne!(a1_id.as_str(), "");

    for i in 1..=3 {
        let tc = ChatEvent::ToolCall {
            id: ToolCallId::new(format!("tc_{i}")),
            name: ToolName::new("fs_read"),
            args_delta: "{}".to_owned(),
        };
        let tr = ChatEvent::ToolResult {
            id: ToolCallId::new(format!("tc_{i}")),
            ok: true,
            preview: "data".to_owned(),
            duration: std::time::Duration::from_millis(10),
        };
        tree.apply_event_to_active_message(&tc)?;
        tree.apply_event_to_active_message(&tr)?;
    }

    let u2_id =
        tree.append_user_message("Second user prompt\nwith second line".to_owned(), vec![])?;
    let a2_id = tree.append_assistant_message("Final response without tools".to_owned())?;
    assert_ne!(a2_id.as_str(), "");

    let anchors = list_human_prompt_anchors(&tree);
    assert_eq!(anchors.len(), 2);
    let anchor_0 = anchors.first().ok_or("missing anchor 0")?;
    let anchor_1 = anchors.get(1).ok_or("missing anchor 1")?;

    assert_eq!(anchor_0.message_id, u1_id);
    assert_eq!(anchor_0.turn_number, 1);
    assert_eq!(anchor_0.message_index, 0);
    assert!(anchor_0.snippet.chars().count() <= MAX_PROMPT_ANCHOR_SNIPPET_CHARS);
    assert!(anchor_0.snippet.ends_with("..."));
    assert_eq!(anchor_0.following_tool_steps, 3);

    assert_eq!(anchor_1.message_id, u2_id);
    assert_eq!(anchor_1.turn_number, 2);
    assert_eq!(anchor_1.snippet, "Second user prompt");
    assert_eq!(anchor_1.following_tool_steps, 0);

    let table = format_prompts_table(&anchors);
    assert!(table.contains("#1"));
    assert!(table.contains("#2"));
    assert!(table.contains("Second user prompt"));
    Ok(())
}

async fn populate_test_conversation(app: &ChatApp) -> Result<ConversationId, Box<dyn Error>> {
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stored_tree = app.get_conversation(&conv_id).await?;
    let sys_id = MessageId::new("sys_0");
    stored_tree.nodes.insert(
        sys_id.clone(),
        MessageNode {
            id: sys_id.clone(),
            parent: None,
            children: Vec::new(),
            message: Message {
                id: sys_id.clone(),
                role: Role::System,
                content: vec![ContentPart::Text(
                    "System instruction invariant.".to_owned(),
                )],
                meta: MessageMeta {
                    token_count: None,
                    model: None,
                    created_at: Some(1),
                    stats: None,
                    parent: None,
                    ..Default::default()
                },
            },
            branch_id: BranchId::new(INITIAL_ROOT_BRANCH_ID),
            created_at: 1,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: None,
            checkpoint_id: None,
            model_binding: None,
        },
    );
    stored_tree.root = Some(sys_id.clone());
    stored_tree.cursor = Some(sys_id);

    let turns = [
        (
            "Initial goal: fix the decode NaN bug in layer 13.",
            "Investigating layer 13 buffers and memory layout. Inspected tensor slice allocations across KDA attention heads 0..16, verified rope frequency tables, and dumped intermediate FP16 activations. Found that m_in scratch buffer aliases the residual stream when sequence length exceeds 512 tokens. Trace dump: [0x0000: 0.12, 0x0004: 0.88, 0x0008: NaN, 0x000c: 0.00, 0x0010: 1.45, 0x0014: NaN, 0x0018: 0.00, 0x001c: 0.00; bias_offset=0x1000, stride=64, head_dim=128, num_heads=16, seq_len=1024, kv_cache_stride=256, allocator=ArenaScratchPool]. Memory layout analysis indicates catastrophic stride overlap.",
        ),
        (
            "Check scratch arena allocation alignment.",
            "Scratch arena alignment is 256 bytes. Dumped full arena allocation trace across 32 steps: step 1 allocated 64KB at offset 0x0000, step 2 allocated 128KB at offset 0x10000, step 3 overwrote poisoned region due to missing reset_watermark() call in forward_layer_13. Arena layout: [base: 0x7fff0000, capacity: 4MB, committed: 2MB, high_watermark: 0x1f0000, guard_pages: true, poison_byte: 0xCC].",
        ),
        (
            "Run unit test suite on attention module.",
            "All attention unit tests passed.",
        ),
        (
            "Prepare final verification summary.",
            "Ready for final sign-off.",
        ),
    ];

    for (user_text, asst_text) in turns {
        stored_tree.append_user_message(user_text.to_owned(), vec![])?;
        stored_tree.append_assistant_message(asst_text.to_owned())?;
    }

    app.save_conversation(&conv_id, stored_tree).await?;
    Ok(conv_id)
}

async fn verify_slash_commands_and_compaction() -> Result<(), Box<dyn Error>> {
    let dir = tempdir()?;
    let app = ChatApp::open(ChatConfig::new(dir.path()), Arc::new(MockBackend::new())).await?;
    let conv_id = populate_test_conversation(&app).await?;

    let prompts_res = app.execute_slash_command(&conv_id, "/prompts").await?;
    let SlashCommandOutcome::Message(prompts_msg) = prompts_res else {
        return Err("expected SlashCommandOutcome::Message from /prompts".into());
    };
    assert!(prompts_msg.contains("#1"));
    assert!(prompts_msg.contains("#4"));
    assert!(prompts_msg.contains("Initial goal: fix the decode NaN bug"));

    let bm_add_1 = app
        .execute_slash_command(
            &conv_id,
            "/bookmark add Decode Root Cause | ScratchArena poison overwrote m_in buffer",
        )
        .await?;
    assert!(bm_add_1.message().unwrap_or("").contains("bm_1"));

    let bm_add_2 = app
        .execute_slash_command(
            &conv_id,
            "/bookmark add Temp Note | Temporary note to delete",
        )
        .await?;
    assert!(bm_add_2.message().unwrap_or("").contains("bm_2"));

    let bm_list = app
        .execute_slash_command(&conv_id, "/bookmark list")
        .await?;
    let list_text = bm_list.message().unwrap_or("");
    assert!(list_text.contains("bm_1"));
    assert!(list_text.contains("bm_2"));
    assert!(list_text.contains("ScratchArena poison overwrote m_in buffer"));

    let bm_rm = app
        .execute_slash_command(&conv_id, "/bookmark rm bm_2")
        .await?;
    assert!(
        bm_rm
            .message()
            .unwrap_or("")
            .contains("Removed bookmark [bm_2]")
    );
    assert_eq!(app.bookmarks().len(), 1);

    let mut event_rx = app.subscribe_events();
    let compact_res = app.execute_slash_command(&conv_id, "/compact").await?;
    let compact_box = compact_res
        .message()
        .ok_or("expected SlashCommandOutcome::Message from /compact")?;
    assert!(compact_box.contains("CONTEXT COMPACTED"));
    assert!(compact_box.contains("1 bookmarks"));

    let emitted = event_rx.try_recv()?;
    assert!(format_cli_compaction_box(&emitted).is_some());
    if let ChatEvent::ContextCompacted {
        before_tokens,
        after_tokens,
        evicted_turns,
        removed_messages,
        preserved_bookmarks_count,
        preserved_user_prompts_count,
        summary,
        ..
    } = emitted
    {
        eprintln!(
            "DEBUG: before_tokens={before_tokens}, after_tokens={after_tokens}, evicted_turns={evicted_turns}"
        );
        assert!(before_tokens > after_tokens);
        assert_eq!(evicted_turns, 2);
        assert!(removed_messages >= 3);
        assert_eq!(preserved_bookmarks_count, 1);
        assert!(preserved_user_prompts_count >= 1);
        assert_ne!(summary.as_str(), "");
    } else {
        return Err("expected ChatEvent::ContextCompacted".into());
    }

    let compacted_tree = app.get_conversation(&conv_id).await?;
    let compacted_msgs = compacted_tree.active_messages();

    let first_msg = compacted_msgs.first().ok_or("missing first message")?;
    assert_eq!(first_msg.role, Role::System);
    if let Some(ContentPart::Text(sys_text)) = first_msg.content.first() {
        assert_eq!(sys_text, "System instruction invariant.");
    } else {
        return Err("expected text part in sys message".into());
    }

    let summary_msg = compacted_msgs
        .iter()
        .find(|m| m.id.as_str().starts_with("summary_"))
        .ok_or("summary node must exist in compacted tree")?;
    if let Some(ContentPart::Text(summary_text)) = summary_msg.content.first() {
        assert!(summary_text.contains("<preserved_bookmarks>"));
        assert!(summary_text.contains("ScratchArena poison overwrote m_in buffer"));
        assert!(summary_text.contains("<preserved_user_prompts>"));
        assert!(summary_text.contains("Initial goal: fix the decode NaN bug in layer 13."));
    } else {
        return Err("expected text part in summary node".into());
    }

    let remaining_user_prompts: Vec<String> = compacted_msgs
        .iter()
        .filter(|m| m.role == Role::User)
        .map(|m| match m.content.first() {
            Some(ContentPart::Text(t)) => t.clone(),
            _ => String::new(),
        })
        .collect();
    assert_eq!(remaining_user_prompts.len(), 2);
    assert_eq!(
        remaining_user_prompts.first().map(String::as_str),
        Some("Run unit test suite on attention module.")
    );
    assert_eq!(
        remaining_user_prompts.get(1).map(String::as_str),
        Some("Prepare final verification summary.")
    );
    Ok(())
}

#[tokio::test]
async fn test_trajectory_digest_and_anchors() -> Result<(), Box<dyn Error>> {
    verify_trajectory_digest_collapsing()?;
    verify_human_prompt_anchors_and_table()?;
    Box::pin(verify_slash_commands_and_compaction()).await?;
    Ok(())
}

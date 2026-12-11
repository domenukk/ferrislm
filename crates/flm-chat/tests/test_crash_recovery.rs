// verification-level: V5
//! Crash recovery fuzz testing: truncating `events.jsonl` and `snapshot.json` at every byte boundary.
#![cfg(test)]

use std::{error::Error, path::PathBuf, time::Duration};

use flm_agent::{Permission, ToolName};
use flm_chat::{
    ConversationId, ConversationStore, ConversationTree, FileConversationStore, FinishReason,
    MessageId, PresetId, ToolCallId, TurnId, TurnStats, Usage,
    events::{ChatEvent, ChatEventRecord},
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp dir in test teardown: {e}"
            );
        }
    }
}

fn build_turn1_content_records(
    conv_id: &ConversationId,
    turn1: &TurnId,
    msg1: MessageId,
) -> Vec<ChatEventRecord> {
    vec![
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::TurnStarted {
                turn: turn1.clone(),
                message: msg1,
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::Reasoning {
                text: "I should analyze the problem thoroughly.\nStep 1: check files.\n".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::Delta {
                text: "Here is the first answer ".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::Delta {
                text: "with detailed explanations.".to_owned(),
            },
        ),
    ]
}

fn build_turn1_tool_records(conv_id: &ConversationId, turn1: &TurnId) -> Vec<ChatEventRecord> {
    vec![
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::ToolCall {
                id: ToolCallId::new("call_001"),
                name: ToolName::new("calculator"),
                args_delta: r#"{"expr": "42 * 2"}"#.to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::ApprovalRequest {
                id: flm_chat::types::ApprovalId::new("appr_001"),
                tool: ToolName::new("calculator"),
                args: serde_json::json!({"expr": "42 * 2"}),
                permission: Permission::Pure,
                config_preview: None,
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::ToolResult {
                id: ToolCallId::new("call_001"),
                ok: true,
                preview: "84".to_owned(),
                duration: Duration::from_millis(15),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn1.clone()),
            ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 15,
                    completion_tokens: 25,
                    total_tokens: 40,
                },
                stats: TurnStats {
                    ttft_ms: 12.5,
                    decode_tok_s: 75.0,
                    total_duration_ms: 300.0,
                    tool_call_count: 1,
                    tokens_generated: 25,
                    prompt_tokens: 15,
                },
            },
        ),
    ]
}

fn build_turn1_records(conv_id: &ConversationId) -> Vec<ChatEventRecord> {
    let turn1 = TurnId::new("turn_1");
    let msg1 = MessageId::new("msg_1");
    let mut records = build_turn1_content_records(conv_id, &turn1, msg1);
    records.extend(build_turn1_tool_records(conv_id, &turn1));
    records
}

fn build_turn2_records(conv_id: &ConversationId) -> Vec<ChatEventRecord> {
    let turn2 = TurnId::new("turn_2");
    let msg2 = MessageId::new("msg_2");

    vec![
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn2.clone()),
            ChatEvent::TurnStarted {
                turn: turn2.clone(),
                message: msg2,
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn2.clone()),
            ChatEvent::Title {
                text: "Math and Calculation".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn2.clone()),
            ChatEvent::Delta {
                text: "Final wrap-up summary.".to_owned(),
            },
        ),
        ChatEventRecord::new(
            conv_id.clone(),
            Some(turn2),
            ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 40,
                    completion_tokens: 10,
                    total_tokens: 50,
                },
                stats: TurnStats::default(),
            },
        ),
    ]
}

fn build_fuzz_records(conv_id: &ConversationId) -> Vec<ChatEventRecord> {
    let mut records = build_turn1_records(conv_id);
    records.extend(build_turn2_records(conv_id));
    records
}

#[tokio::test]
async fn test_fuzz_truncate_events_log_at_every_byte() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-crash-fuzz-1")?;
    let store = FileConversationStore::new(temp_dir.path());
    let conv_id = ConversationId::new("conv_crash_fuzz_1");

    // 1. Build a multi-turn conversation tree and save initial snapshot
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let u1 = tree.append_user_message("First question for crash test".to_owned(), Vec::new())?;
    assert_ne!(u1.as_str(), "");
    let a1 = tree.append_assistant_placeholder(None)?;
    assert_ne!(a1.as_str(), "");

    store.save_snapshot(&conv_id, &tree).await?;

    // 2. Append rich sequence of event records
    let events = build_fuzz_records(&conv_id);
    store.append_events(&conv_id, &events).await?;

    let events_path = temp_dir
        .path()
        .join("conversations")
        .join(conv_id.as_str())
        .join("events.jsonl");
    let full_bytes = tokio::fs::read(&events_path).await?;
    assert_ne!(full_bytes.len(), 0);

    // 3. Fuzzing loop: Truncate events.jsonl at EVERY byte boundary from 0 to N
    for cut_offset in 0..=full_bytes.len() {
        let truncated = full_bytes.get(..cut_offset).ok_or("offset slice failed")?;
        tokio::fs::write(&events_path, truncated).await?;

        let loaded = store.load_conversation(&conv_id).await;
        assert!(
            loaded.is_ok(),
            "load_conversation failed at byte offset {cut_offset}"
        );

        let recovered_tree = loaded.map_err(|e| format!("load err: {e}"))?;
        assert_eq!(recovered_tree.conversation_id, conv_id);
        assert!(
            recovered_tree.validate_invariants().is_ok(),
            "recovered tree violated invariants at offset {cut_offset}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_fuzz_corrupted_snapshot_fallback() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-chat-snap-fuzz-1")?;
    let store = FileConversationStore::new(temp_dir.path());
    let conv_id = ConversationId::new("conv_snap_fuzz_1");

    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let msg_id = tree.append_user_message("Snapshot test".to_owned(), Vec::new())?;
    assert_ne!(msg_id.as_str(), "");

    store.save_snapshot(&conv_id, &tree).await?;

    let snap_path = temp_dir
        .path()
        .join("conversations")
        .join(conv_id.as_str())
        .join("snapshot.json");
    let snap_bytes = tokio::fs::read(&snap_path).await?;

    for cut_offset in 0..=snap_bytes.len() {
        let truncated = snap_bytes.get(..cut_offset).ok_or("offset slice failed")?;
        tokio::fs::write(&snap_path, truncated).await?;

        let loaded = store.load_conversation(&conv_id).await;
        assert!(
            loaded.is_ok(),
            "load_conversation with truncated snapshot failed at offset {cut_offset}"
        );
        let loaded_tree = loaded.map_err(|e| format!("load err: {e}"))?;
        assert_eq!(loaded_tree.conversation_id, conv_id);
    }
    Ok(())
}

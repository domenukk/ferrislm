// verification-level: V5
//! Integration tests for durable streaming deltas and group-commit buffer (`L69.D.2`).
//!
//! Design: `docs/design/persistence_and_resume.md` §3.2.
//! Acceptance criteria:
//! - Streaming deltas appended through group-commit buffer flushed every <= 50 ms or 16 tokens.
//! - Readers materialize the in-flight/interrupted message from the event log.
//! - Writer task killed mid-stream: materialized message equals the flushed prefix.
//! - `TurnCommitted` compacts trailing micro-deltas into consolidated records.
#![cfg(test)]

use std::{error::Error, sync::Arc, time::Duration};

use flm_chat::{
    ConversationId, ConversationStore, ConversationTree, GroupCommitBuffer, MessageId, PresetId,
    PushResult, RedbTrajectoryStore, TurnExecutionStatus, TurnId,
    durable_deltas::{GROUP_COMMIT_MAX_LATENCY, GROUP_COMMIT_TOKEN_THRESHOLD},
    events::{ChatEvent, ChatEventRecord, EventId},
};

const TEST_CONVERSATION_ID: &str = "conv_durable_deltas_test";
const TEST_TURN_ID: &str = "turn_stream_001";
const TEST_MSG_ID: &str = "msg_assistant_001";
const INITIAL_USER_QUERY: &str = "Explain quantum computing in detail";

const CHUNK_1_TOKENS: [u32; 10] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
const CHUNK_1_TEXT: &str = "Quantum computing ";

const CHUNK_2_TOKENS: [u32; 6] = [111, 112, 113, 114, 115, 116];
const CHUNK_2_TEXT: &str = "uses qubits ";

const CHUNK_3_TOKENS: [u32; 16] = [
    117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
];
const CHUNK_3_TEXT: &str = "to perform parallel calculations exponentially ";

const CHUNK_4_UNFLUSHED_TOKENS: [u32; 5] = [133, 134, 135, 136, 137];
const CHUNK_4_UNFLUSHED_TEXT: &str = "faster than classic ";

const THINKING_CHUNK_1_TOKENS: [u32; 8] = [201, 202, 203, 204, 205, 206, 207, 208];
const THINKING_CHUNK_1_TEXT: &str = "Thinking about quantum states... ";

const THINKING_CHUNK_2_TOKENS: [u32; 8] = [209, 210, 211, 212, 213, 214, 215, 216];
const THINKING_CHUNK_2_TEXT: &str = "Superposition enables concurrency. ";

fn setup_tree(conv_id: &ConversationId) -> Result<ConversationTree, Box<dyn Error>> {
    let mut tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
    let _user_msg_id = tree.append_user_message(INITIAL_USER_QUERY.to_owned(), Vec::new())?;
    Ok(tree)
}

fn extract_text(msg: &flm_agent::Message) -> String {
    let mut out = String::new();
    for part in &msg.content {
        if let flm_agent::ContentPart::Text(t) = part {
            out.push_str(t);
        }
    }
    out
}

fn extract_reasoning(msg: &flm_agent::Message) -> String {
    let mut out = String::new();
    for part in &msg.content {
        if let flm_agent::ContentPart::Reasoning(t) = part {
            out.push_str(t);
        }
    }
    out
}

#[tokio::test]
async fn test_writer_killed_mid_stream_assert_materialized_message_equals_flushed_prefix()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store: Arc<dyn ConversationStore> = Arc::new(RedbTrajectoryStore::open(dir.path()).await?);
    let conv_id = ConversationId::new(TEST_CONVERSATION_ID);
    let turn_id = TurnId::new(TEST_TURN_ID);
    let msg_id = MessageId::new(TEST_MSG_ID);

    let tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;
    store.save_index(&[tree.summary()]).await?;

    let turn_start_record = ChatEventRecord {
        id: EventId::new("evt_turn_started"),
        conversation_id: conv_id.clone(),
        turn_id: Some(turn_id.clone()),
        timestamp: 1_700_000_000,
        event: ChatEvent::TurnStarted {
            turn: turn_id.clone(),
            message: msg_id.clone(),
        },
    };
    store.append_events(&conv_id, &[turn_start_record]).await?;

    let expected_flushed_prefix = format!("{CHUNK_1_TEXT}{CHUNK_2_TEXT}{CHUNK_3_TEXT}");
    assert_eq!(
        CHUNK_1_TOKENS.len() + CHUNK_2_TOKENS.len(),
        GROUP_COMMIT_TOKEN_THRESHOLD
    );
    assert_eq!(CHUNK_3_TOKENS.len(), GROUP_COMMIT_TOKEN_THRESHOLD);

    let store_for_writer = Arc::clone(&store);
    let conv_id_writer = conv_id.clone();
    let turn_id_writer = turn_id.clone();

    let writer_task = tokio::spawn(async move {
        let mut buffer = GroupCommitBuffer::new(conv_id_writer, turn_id_writer, store_for_writer);

        let res1 = buffer
            .push_assistant_chunk(CHUNK_1_TOKENS.to_vec(), CHUNK_1_TEXT)
            .await
            .unwrap();
        assert_eq!(res1, PushResult::Buffered);
        assert_eq!(buffer.flushed_tokens_count(), 0);

        let res2 = buffer
            .push_assistant_chunk(CHUNK_2_TOKENS.to_vec(), CHUNK_2_TEXT)
            .await
            .unwrap();
        assert!(matches!(res2, PushResult::Flushed { .. }));
        assert_eq!(buffer.flushed_tokens_count(), GROUP_COMMIT_TOKEN_THRESHOLD);

        let res3 = buffer
            .push_assistant_chunk(CHUNK_3_TOKENS.to_vec(), CHUNK_3_TEXT)
            .await
            .unwrap();
        assert!(matches!(res3, PushResult::Flushed { .. }));
        assert_eq!(
            buffer.flushed_tokens_count(),
            GROUP_COMMIT_TOKEN_THRESHOLD * 2
        );

        let res4 = buffer
            .push_assistant_chunk(CHUNK_4_UNFLUSHED_TOKENS.to_vec(), CHUNK_4_UNFLUSHED_TEXT)
            .await
            .unwrap();
        assert_eq!(res4, PushResult::Buffered);
        assert_eq!(
            buffer.buffered_tokens_count(),
            CHUNK_4_UNFLUSHED_TOKENS.len()
        );

        tokio::time::sleep(Duration::from_hours(1)).await;
    });

    tokio::time::sleep(Duration::from_millis(50)).await;

    writer_task.abort();
    let join_err = writer_task.await;
    assert!(join_err.is_err(), "writer task must have been aborted");
    assert!(join_err.unwrap_err().is_cancelled());

    let materialized_tree = store.materialize_conversation(&conv_id).await?;
    let active_messages = materialized_tree.active_messages();
    assert_eq!(
        active_messages.len(),
        2,
        "must have user prompt and materialized assistant message"
    );

    let assistant_msg = active_messages.last().ok_or("missing assistant message")?;
    assert_eq!(assistant_msg.id, msg_id);

    let materialized_content = extract_text(assistant_msg);
    assert_eq!(
        materialized_content, expected_flushed_prefix,
        "materialized message must equal exactly the flushed prefix"
    );

    assert!(
        !materialized_content.contains(CHUNK_4_UNFLUSHED_TEXT),
        "materialized message must NOT contain unflushed tokens lost during crash"
    );

    let cursor_node = materialized_tree
        .path_to_cursor()
        .last()
        .copied()
        .ok_or("missing cursor node")?;
    assert_eq!(
        cursor_node.execution_status,
        Some(TurnExecutionStatus::Streaming),
        "interrupted message must remain in Streaming execution status"
    );

    Ok(())
}

#[tokio::test]
async fn test_flush_triggered_by_50ms_latency_before_writer_killed() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store: Arc<dyn ConversationStore> = Arc::new(RedbTrajectoryStore::open(dir.path()).await?);
    let conv_id = ConversationId::new("conv_durable_latency_test");
    let turn_id = TurnId::new("turn_latency_001");
    let msg_id = MessageId::new("msg_latency_001");

    let tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;

    let turn_start_record = ChatEventRecord {
        id: EventId::new("evt_turn_started_lat"),
        conversation_id: conv_id.clone(),
        turn_id: Some(turn_id.clone()),
        timestamp: 1_700_000_000,
        event: ChatEvent::TurnStarted {
            turn: turn_id.clone(),
            message: msg_id.clone(),
        },
    };
    store.append_events(&conv_id, &[turn_start_record]).await?;

    let small_tokens = vec![501, 502, 503, 504, 505];
    let small_text = "Small latency chunk.";
    assert!(small_tokens.len() < GROUP_COMMIT_TOKEN_THRESHOLD);

    let unflushed_tokens = vec![506, 507];
    let unflushed_text = " Never persisted.";

    let store_for_writer = Arc::clone(&store);
    let conv_id_writer = conv_id.clone();
    let turn_id_writer = turn_id.clone();

    let writer_task = tokio::spawn(async move {
        let mut buffer = GroupCommitBuffer::new(conv_id_writer, turn_id_writer, store_for_writer);

        let res = buffer
            .push_assistant_chunk(small_tokens, small_text)
            .await
            .unwrap();
        assert_eq!(res, PushResult::Buffered);

        tokio::time::sleep(GROUP_COMMIT_MAX_LATENCY + Duration::from_millis(20)).await;

        let flushed = buffer.flush_if_due().await.unwrap();
        assert!(flushed, "latency flush must have triggered");
        assert_eq!(buffer.flushed_tokens_count(), 5);

        let res_unflushed = buffer
            .push_assistant_chunk(unflushed_tokens, unflushed_text)
            .await
            .unwrap();
        assert_eq!(res_unflushed, PushResult::Buffered);

        tokio::time::sleep(Duration::from_hours(1)).await;
    });

    tokio::time::sleep(Duration::from_millis(100)).await;

    writer_task.abort();
    let join_err = writer_task.await;
    assert!(join_err.is_err());
    assert!(join_err.unwrap_err().is_cancelled());

    let materialized_tree = store.materialize_conversation(&conv_id).await?;
    let active_messages = materialized_tree.active_messages();
    let assistant_msg = active_messages.last().ok_or("missing assistant message")?;

    assert_eq!(extract_text(assistant_msg), small_text);
    assert!(!extract_text(assistant_msg).contains(unflushed_text));

    Ok(())
}

#[tokio::test]
async fn test_turn_committed_compacts_deltas_and_saves_snapshot() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let store: Arc<dyn ConversationStore> = Arc::new(RedbTrajectoryStore::open(dir.path()).await?);
    let conv_id = ConversationId::new("conv_durable_compaction_test");
    let turn_id = TurnId::new("turn_compaction_001");
    let msg_id = MessageId::new("msg_compaction_001");

    let mut tree = setup_tree(&conv_id)?;
    store.save_snapshot(&conv_id, &tree).await?;

    let turn_start_record = ChatEventRecord {
        id: EventId::new("evt_turn_started_comp"),
        conversation_id: conv_id.clone(),
        turn_id: Some(turn_id.clone()),
        timestamp: 1_700_000_000,
        event: ChatEvent::TurnStarted {
            turn: turn_id.clone(),
            message: msg_id.clone(),
        },
    };
    store
        .append_events(&conv_id, std::slice::from_ref(&turn_start_record))
        .await?;
    tree.apply_event_to_active_message(&turn_start_record.event)?;

    let mut buffer = GroupCommitBuffer::new(conv_id.clone(), turn_id.clone(), Arc::clone(&store));

    buffer
        .push_thinking_chunk(THINKING_CHUNK_1_TOKENS.to_vec(), THINKING_CHUNK_1_TEXT)
        .await?;
    buffer
        .push_thinking_chunk(THINKING_CHUNK_2_TOKENS.to_vec(), THINKING_CHUNK_2_TEXT)
        .await?;

    buffer
        .push_assistant_chunk(CHUNK_1_TOKENS.to_vec(), CHUNK_1_TEXT)
        .await?;
    buffer
        .push_assistant_chunk(CHUNK_2_TOKENS.to_vec(), CHUNK_2_TEXT)
        .await?;
    buffer
        .push_assistant_chunk(CHUNK_3_TOKENS.to_vec(), CHUNK_3_TEXT)
        .await?;

    let events_before_commit = store.load_events(&conv_id).await?;
    let delta_count_before = events_before_commit
        .iter()
        .filter(|e| {
            matches!(
                e.event,
                ChatEvent::AssistantDelta { .. } | ChatEvent::ThinkingDelta { .. }
            )
        })
        .count();
    assert!(
        delta_count_before >= 2,
        "multiple deltas should exist before compaction: got {delta_count_before}"
    );

    let summary = buffer.commit_turn(&mut tree).await?;
    assert_eq!(summary.committed_turn_id, turn_id);
    assert_eq!(summary.deltas_before, delta_count_before);
    assert_eq!(summary.deltas_after, 3); // 1 thinking + 1 assistant + 1 TurnCommitted
    assert_eq!(
        summary.total_assistant_tokens,
        CHUNK_1_TOKENS.len() + CHUNK_2_TOKENS.len() + CHUNK_3_TOKENS.len()
    );
    assert_eq!(
        summary.total_thinking_tokens,
        THINKING_CHUNK_1_TOKENS.len() + THINKING_CHUNK_2_TOKENS.len()
    );

    let events_after_commit = store.load_events(&conv_id).await?;
    let assistant_deltas_after = events_after_commit
        .iter()
        .filter(|e| matches!(e.event, ChatEvent::AssistantDelta { .. }))
        .count();
    let thinking_deltas_after = events_after_commit
        .iter()
        .filter(|e| matches!(e.event, ChatEvent::ThinkingDelta { .. }))
        .count();
    let commit_events_after = events_after_commit
        .iter()
        .filter(|e| matches!(e.event, ChatEvent::TurnCommitted { .. }))
        .count();

    assert_eq!(
        assistant_deltas_after, 1,
        "must be compacted to 1 assistant delta"
    );
    assert_eq!(
        thinking_deltas_after, 1,
        "must be compacted to 1 thinking delta"
    );
    assert_eq!(commit_events_after, 1, "must contain TurnCommitted record");

    let loaded_from_snapshot = store.load_conversation(&conv_id).await?;
    let loaded_active_msg = loaded_from_snapshot
        .active_messages()
        .into_iter()
        .last()
        .ok_or("missing message")?;

    let expected_assistant_full = format!("{CHUNK_1_TEXT}{CHUNK_2_TEXT}{CHUNK_3_TEXT}");
    assert_eq!(extract_text(&loaded_active_msg), expected_assistant_full);

    let expected_thinking_full = format!("{THINKING_CHUNK_1_TEXT}{THINKING_CHUNK_2_TEXT}");
    assert_eq!(
        extract_reasoning(&loaded_active_msg),
        expected_thinking_full
    );

    let cursor_node = loaded_from_snapshot
        .path_to_cursor()
        .last()
        .copied()
        .ok_or("missing cursor")?;
    assert_eq!(
        cursor_node.execution_status,
        Some(TurnExecutionStatus::Completed),
        "committed turn must have status Completed"
    );

    let second_commit = buffer.commit_turn(&mut tree).await;
    assert!(second_commit.is_err(), "double commit must fail");

    Ok(())
}

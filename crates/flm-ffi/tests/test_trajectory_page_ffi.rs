// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the FFI trajectory paging entrypoints.
//!
//! Verifies:
//! - Uninitialized app and malformed identifiers surface typed errors.
//! - An empty conversation yields an empty page with no anchors.
//! - A completed turn (driven through a deterministic mock backend) is read
//!   back from the Rust store through `load_messages_page` and
//!   `load_message_full_payload`, including after an app restart.
//! - Paging with `before_index` walks older slices with correct bounds.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_agent::{DirectiveKind, MockScriptBackend, ScriptDirective};
use flm_chat::{
    ChatError, ContentPart, ConversationId, DEFAULT_MODEL_NAME, MessageId, ModelStatus, Role,
    TrajectoryPage, UserInput,
};
use flm_ffi::{
    api::{
        app::init_app,
        conversation::{create_conversation, load_message_full_payload, load_messages_page},
        dto::AppConfig,
    },
    get_app, reset_app, set_custom_backend,
};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const PAGE_LIMIT: usize = 50;
const SMALL_PAGE_LIMIT: usize = 3;
const TURN_COUNT: usize = 4;
const MESSAGES_PER_TURN: usize = 2;
const MALFORMED_CONVERSATION_ID: &str = "not a valid id!";
const UNKNOWN_MESSAGE_ID: &str = "msg_does_not_exist";
const PRESET_ASSISTANT: &str = "assistant";
const MOCK_REPLY: &str = "Persisted reply from the mock backend.";

fn create_test_config(temp_dir: &tempfile::TempDir) -> AppConfig {
    AppConfig {
        store_dir: temp_dir.path().to_string_lossy().to_string(),
        models_dir: None,
        max_conversations: Some(50),
        snapshot_interval_turns: Some(5),
        default_preset: Some(PRESET_ASSISTANT.to_owned()),
        max_turn_tokens: Some(2048),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    }
}

async fn boot_with_mock_backend(temp_dir: &tempfile::TempDir) -> Result<(), Box<dyn Error>> {
    reset_app();
    let mut directives = Vec::with_capacity(TURN_COUNT * 2);
    for _ in 0..TURN_COUNT {
        directives.push(ScriptDirective {
            emit: Some(DirectiveKind::Text),
            text: Some(MOCK_REPLY.to_owned()),
            ..Default::default()
        });
        directives.push(ScriptDirective {
            emit: Some(DirectiveKind::Done),
            ..Default::default()
        });
    }
    set_custom_backend(Arc::new(MockScriptBackend::new(directives)));
    init_app(create_test_config(temp_dir)).await?;
    get_app()?
        .set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(())
}

/// Drives one full turn and drains the event stream until the store has acknowledged the save.
async fn run_turn(conv: &ConversationId, prompt: &str) -> Result<(), Box<dyn Error>> {
    let mut stream = get_app()?
        .send(conv.clone(), UserInput::text(prompt))
        .await?;
    while let Some(event) = stream.next().await {
        if let flm_chat::ChatEvent::Error(err) = event {
            return Err(Box::new(err));
        }
    }
    Ok(())
}

fn text_of(parts: &[ContentPart]) -> String {
    parts
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn assert_page_bounds(page: &TrajectoryPage, start: usize, end: usize, total: usize) {
    assert_eq!(page.start_index, start, "start_index");
    assert_eq!(page.end_index, end, "end_index");
    assert_eq!(page.total_messages, total, "total_messages");
    assert_eq!(page.messages.len(), end - start, "slice length");
    assert_eq!(page.has_older, start > 0, "has_older");
}

#[tokio::test]
async fn test_trajectory_page_uninitialized_and_malformed() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    reset_app();

    let uninit = load_messages_page("conv_any".to_owned(), None, PAGE_LIMIT).await;
    assert!(
        matches!(uninit, Err(ChatError::Internal { .. })),
        "uninitialized app must surface Internal error, got {uninit:?}"
    );

    let temp_dir = tempfile::tempdir()?;
    boot_with_mock_backend(&temp_dir).await?;

    let malformed =
        load_messages_page(MALFORMED_CONVERSATION_ID.to_owned(), None, PAGE_LIMIT).await;
    assert!(
        matches!(malformed, Err(ChatError::MalformedId { .. })),
        "malformed conversation id must be rejected, got {malformed:?}"
    );

    let conv = create_conversation(PRESET_ASSISTANT.to_owned()).await?;
    let malformed_msg = load_message_full_payload(conv, MALFORMED_CONVERSATION_ID.to_owned()).await;
    assert!(
        matches!(malformed_msg, Err(ChatError::MalformedId { .. })),
        "malformed message id must be rejected, got {malformed_msg:?}"
    );

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_trajectory_page_empty_conversation() -> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    let temp_dir = tempfile::tempdir()?;
    boot_with_mock_backend(&temp_dir).await?;

    let conv = create_conversation(PRESET_ASSISTANT.to_owned()).await?;
    let page = load_messages_page(conv.clone(), None, PAGE_LIMIT).await?;
    assert_page_bounds(&page, 0, 0, 0);
    assert_eq!(page.human_prompt_anchors.len(), 0);

    let missing = load_message_full_payload(conv, UNKNOWN_MESSAGE_ID.to_owned()).await?;
    assert_eq!(missing, None, "unknown message id must yield None");

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_trajectory_page_round_trips_completed_turns_and_restart() -> Result<(), Box<dyn Error>>
{
    let _lock = TEST_MUTEX.lock().await;
    let temp_dir = tempfile::tempdir()?;
    boot_with_mock_backend(&temp_dir).await?;

    let conv = create_conversation(PRESET_ASSISTANT.to_owned()).await?;
    let conv_id = ConversationId::try_from(conv.as_str())?;
    for turn in 0..TURN_COUNT {
        run_turn(&conv_id, &format!("prompt {turn}")).await?;
    }
    let total = TURN_COUNT * MESSAGES_PER_TURN;

    // Newest page (no cursor) returns the whole trajectory when it fits.
    let page = load_messages_page(conv.clone(), None, PAGE_LIMIT).await?;
    assert_page_bounds(&page, 0, total, total);
    assert_eq!(page.human_prompt_anchors.len(), TURN_COUNT);

    let first_user = page.messages.first().ok_or_else(|| ChatError::Internal {
        details: "page must contain the first user message".to_owned(),
    })?;
    assert_eq!(first_user.role, Role::User);
    assert_eq!(text_of(&first_user.content), "prompt 0");
    assert!(first_user.created_at_secs.is_some());

    let last_assistant = page.messages.last().ok_or_else(|| ChatError::Internal {
        details: "page must contain the last assistant message".to_owned(),
    })?;
    assert_eq!(last_assistant.role, Role::Assistant);
    assert_eq!(text_of(&last_assistant.content), MOCK_REPLY);
    assert!(
        last_assistant.stats.is_some(),
        "assistant turn must carry persisted TurnStats"
    );
    assert_eq!(last_assistant.sibling_branches.len(), 1);
    assert_eq!(last_assistant.active_sibling_index, 0);

    // Older-page walk with a small limit.
    let newest = load_messages_page(conv.clone(), None, SMALL_PAGE_LIMIT).await?;
    assert_page_bounds(&newest, total - SMALL_PAGE_LIMIT, total, total);
    let older =
        load_messages_page(conv.clone(), Some(newest.start_index), SMALL_PAGE_LIMIT).await?;
    assert_page_bounds(
        &older,
        total - 2 * SMALL_PAGE_LIMIT,
        total - SMALL_PAGE_LIMIT,
        total,
    );
    let oldest =
        load_messages_page(conv.clone(), Some(older.start_index), SMALL_PAGE_LIMIT).await?;
    assert_page_bounds(&oldest, 0, total - 2 * SMALL_PAGE_LIMIT, total);
    let walked: Vec<MessageId> = oldest
        .messages
        .iter()
        .chain(older.messages.iter())
        .chain(newest.messages.iter())
        .map(|m| m.id.clone())
        .collect();
    let expected: Vec<MessageId> = page.messages.iter().map(|m| m.id.clone()).collect();
    assert_eq!(
        walked, expected,
        "paged walk must reproduce the full trajectory"
    );

    // Full payload lookup for a known message.
    let payload = load_message_full_payload(conv.clone(), last_assistant.id.as_str().to_owned())
        .await?
        .ok_or_else(|| ChatError::Internal {
            details: "persisted assistant message must be found".to_owned(),
        })?;
    assert_eq!(&payload, last_assistant);

    // Restart: the redb store, not process memory, is the store of record.
    reset_app();
    init_app(create_test_config(&temp_dir)).await?;
    let reloaded = load_messages_page(conv, None, PAGE_LIMIT).await?;
    assert_eq!(reloaded, page, "trajectory must be identical after restart");

    reset_app();
    Ok(())
}

#[tokio::test]
async fn test_list_overview_conversations_rpc_enriches_ago_and_live_status_label()
-> Result<(), Box<dyn Error>> {
    let _lock = TEST_MUTEX.lock().await;
    let temp_dir = tempfile::tempdir()?;
    boot_with_mock_backend(&temp_dir).await?;

    let conv = create_conversation(PRESET_ASSISTANT.to_owned()).await?;
    let conv_id = ConversationId::try_from(conv.as_str())?;
    run_turn(&conv_id, "Check kernel memory barriers").await?;

    let rpc_json = flm_ffi::api::conversation::handle_conversation_rpc_json(
        r#"{"op":"list_overview_conversations","include_archived":false}"#,
    )
    .map_err(|e| ChatError::Internal { details: e })?;
    let items: Vec<serde_json::Value> = serde_json::from_str(&rpc_json)?;
    let entry = items
        .iter()
        .find(|item| item.get("id").and_then(serde_json::Value::as_str) == Some(conv.as_str()))
        .ok_or_else(|| ChatError::Internal {
            details: "missing conversation in list_overview_conversations".to_owned(),
        })?;
    assert_eq!(
        entry
            .get("last_message_preview")
            .and_then(serde_json::Value::as_str),
        Some(MOCK_REPLY)
    );
    assert_eq!(
        entry
            .get("last_message_ago")
            .and_then(serde_json::Value::as_str),
        Some("just now")
    );
    assert!(
        entry.get("live_status_label").is_none(),
        "idle conversation should omit live_status_label"
    );

    // Transition conversation to `Waiting` for 2 subagents and verify RPC enrichment.
    let updated = get_app()?
        .update_conversation_live_state(
            &conv_id,
            flm_chat::ConversationLiveState::Waiting {
                reason: "Waiting for 2 subagents".to_owned(),
                subagents_running: 2,
            },
            None,
        )
        .await?;
    assert_eq!(updated.id.as_str(), conv_id.as_str());

    let live_rpc_json = flm_ffi::api::conversation::handle_conversation_rpc_json(
        r#"{"op":"list_overview_conversations","include_archived":false}"#,
    )
    .map_err(|e| ChatError::Internal { details: e })?;
    let live_items: Vec<serde_json::Value> = serde_json::from_str(&live_rpc_json)?;
    let live_entry = live_items
        .iter()
        .find(|item| item.get("id").and_then(serde_json::Value::as_str) == Some(conv.as_str()))
        .ok_or_else(|| ChatError::Internal {
            details: "missing live conversation in list_overview_conversations".to_owned(),
        })?;
    assert_eq!(
        live_entry
            .get("live_status_label")
            .and_then(serde_json::Value::as_str),
        Some("Waiting for 2 subagents")
    );
    assert_eq!(
        live_entry
            .get("last_message_preview")
            .and_then(serde_json::Value::as_str),
        Some(MOCK_REPLY),
        "transitioning to Waiting with None preview must preserve last_message_preview"
    );

    reset_app();
    Ok(())
}

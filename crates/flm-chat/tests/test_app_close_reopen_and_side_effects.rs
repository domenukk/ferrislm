// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for application lifecycle: clean shutdown, reopening,
//! crash/unclean termination side-effects, dangling turn reconciliation, and state durability.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, ConversationLiveState, ConversationStore,
    DEFAULT_MODEL_NAME, ModelStatus, Page, PendingDecisionKind, PresetId, RedbTrajectoryStore,
    TurnExecutionStatus, UnreadBadgeKind, UserInput, events::ChatEvent,
};
use flm_config::ExtKeyName;

const TEST_ATTACHMENT_FILENAME: &str = "lifecycle_notes.txt";
const TEST_ATTACHMENT_PAYLOAD: &[u8] = b"Clean close and reopen persistence verification";
const TEST_ATTACHMENT_MIME: &str = "text/plain";

const TEST_CONV_ORIGINAL_TITLE: &str = "Original Lifecycle Conversation";
const TEST_CONV_RENAMED_TITLE: &str = "Renamed Lifecycle Conversation";

const TEST_USER_PROMPT_1: &str = "First turn prior to application shutdown";
const TEST_ASSISTANT_REPLY_1: &str = "Acknowledging first turn before shutdown.";

const TEST_USER_PROMPT_2: &str = "Second turn following application reopen";
const TEST_ASSISTANT_REPLY_2: &str = "Acknowledging second turn after successful reopen.";

const TEST_ORPHAN_USER_PROMPT: &str = "Turn left in dangling state before simulated crash";
const TEST_ORPHAN_ASSISTANT_REPLY: &str = "Partial stream cut off by simulated power loss";

const TEST_RECOVERY_PROMPT: &str = "Turn initiated after recovering from unclosed streaming state";
const TEST_RECOVERY_REPLY: &str = "Recovery turn generated cleanly on reconciled conversation.";

const TEST_DECISION_CALL_ID: &str = "call_fs_write_999";
const TEST_DECISION_TOOL_NAME: &str = "write_workspace_file";
const TEST_DECISION_RISK: &str = "Modifying source file in active workspace";
const TEST_ANSWER_CONFIRMATION: &str = "proceed";

const TEST_EXT_CONFIG_KEY: &str = "ui.theme_preference";
const TEST_EXT_CONFIG_VALUE: &str = "nord_custom";

const TEST_MAX_CONTEXT_TOKENS: u32 = 8192;
const TEST_EVENT_TIMEOUT_SECS: u64 = 5;

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(
                path = %self.path.display(),
                "failed to remove temp test dir in teardown: {e}"
            );
        }
    }
}

#[derive(Debug, Clone)]
struct PredictableTestBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
}

impl PredictableTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_MAX_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn enqueue_reply(&self, text: &str) -> Result<(), Box<dyn Error>> {
        let events = vec![TokenEvent::Content(text.to_owned()), TokenEvent::Finish];
        self.responses
            .lock()
            .map_err(|e| std::io::Error::other(format!("mutex poisoned in enqueue_reply: {e}")))?
            .push(events);
        Ok(())
    }
}

#[derive(Debug)]
struct PredictableTestHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for PredictableTestHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.events.next()
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
    }
}

impl InferenceBackend for PredictableTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    vec![TokenEvent::Finish]
                } else {
                    guard.remove(0)
                }
            }
            Err(e) => {
                tracing::warn!("poisoned responses lock in PredictableTestBackend: {e}");
                Vec::new()
            }
        };
        let handle: Box<dyn GenerationHandle> = Box::new(PredictableTestHandle {
            events: events.into_iter(),
            aborted: Arc::new(AtomicBool::new(false)),
        });
        Box::pin(async move { Ok(handle) })
    }
}

async fn open_configured_app(
    store_dir: &Path,
    backend: Arc<PredictableTestBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let mut cfg = ChatConfig::new(store_dir);
    let ext_key = ExtKeyName::parse(TEST_EXT_CONFIG_KEY)?;
    cfg.agent_config
        .ext
        .insert(ext_key, TEST_EXT_CONFIG_VALUE.into())?;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

async fn drain_turn_and_collect_text(
    mut stream: flm_chat::TurnStream,
) -> Result<String, Box<dyn Error>> {
    let mut collected = String::new();
    let timeout = Duration::from_secs(TEST_EVENT_TIMEOUT_SECS);
    while let Ok(Some(event)) = tokio::time::timeout(timeout, stream.next()).await {
        if let ChatEvent::Delta { text } = event {
            collected.push_str(&text);
        }
    }
    Ok(collected)
}

#[tokio::test]
async fn test_clean_app_close_and_reopen_persists_full_tree_and_state() -> Result<(), Box<dyn Error>>
{
    let temp_dir = TempTestDir::new("test-clean-close-reopen")?;
    let backend = Arc::new(PredictableTestBackend::new());
    backend.enqueue_reply(TEST_ASSISTANT_REPLY_1)?;

    let conv_id: ConversationId;

    // Phase 1: Initialize ChatApp, build state, execute first turn, pin and focus conversation.
    {
        let app = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;

        let _att_ref = app
            .attachments()
            .store(
                TEST_ATTACHMENT_FILENAME,
                TEST_ATTACHMENT_PAYLOAD,
                Some(TEST_ATTACHMENT_MIME),
            )
            .await?;

        conv_id = app.create(PresetId::assistant()).await?;
        let _title_summary = app
            .update_conversation_title(&conv_id, TEST_CONV_ORIGINAL_TITLE)
            .await?;

        let stream = app
            .send(conv_id.clone(), UserInput::text(TEST_USER_PROMPT_1))
            .await?;
        let reply_text = drain_turn_and_collect_text(stream).await?;
        assert_eq!(reply_text, TEST_ASSISTANT_REPLY_1);

        let _pinned_summary = app.set_conversation_pinned(&conv_id, true).await?;
        let _focus = app.set_conversation_focus(Some(conv_id.clone())).await?;
        let _renamed = app
            .update_conversation_title(&conv_id, TEST_CONV_RENAMED_TITLE)
            .await?;

        // Graceful shutdown: flushes ledger, drains turns/timers, saves snapshots.
        app.shutdown().await?;
    }

    // Phase 2: Reopen ChatApp on the same store directory.
    backend.enqueue_reply(TEST_ASSISTANT_REPLY_2)?;
    {
        let app_reopened = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;

        // 1. Verify conversation tree persistence across shutdown.
        let tree = app_reopened.get_conversation(&conv_id).await?;
        assert_eq!(tree.title, TEST_CONV_RENAMED_TITLE);
        let active_msgs = tree.active_messages();
        assert!(active_msgs.len() >= 2);
        assert!(
            active_msgs
                .iter()
                .any(|m| format!("{:?}", m.content).contains(TEST_USER_PROMPT_1))
        );
        assert!(
            active_msgs
                .iter()
                .any(|m| format!("{:?}", m.content).contains(TEST_ASSISTANT_REPLY_1))
        );

        // 2. Verify overview index metadata restoration.
        let summaries = app_reopened.conversations(Page::default()).await?;
        let conv_summary = summaries.iter().find(|s| s.id == conv_id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "conversation summary missing after reopen",
            )
        })?;
        assert_eq!(conv_summary.title, TEST_CONV_RENAMED_TITLE);
        assert!(conv_summary.is_pinned);
        assert_eq!(conv_summary.live_state, ConversationLiveState::Idle);

        // 3. Verify session state restoration (active_conversation_id).
        let session = app_reopened.get_session_state().await?.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "session state missing after reopen",
            )
        })?;
        assert_eq!(session.active_conversation_id, Some(conv_id.clone()));

        // 4. Verify executing a subsequent turn on the reopened conversation succeeds cleanly.
        let stream2 = app_reopened
            .send(conv_id.clone(), UserInput::text(TEST_USER_PROMPT_2))
            .await?;
        let reply_text2 = drain_turn_and_collect_text(stream2).await?;
        assert_eq!(reply_text2, TEST_ASSISTANT_REPLY_2);

        let final_tree = app_reopened.get_conversation(&conv_id).await?;
        let final_msgs = final_tree.active_messages();
        assert!(
            final_msgs
                .iter()
                .any(|m| format!("{:?}", m.content).contains(TEST_USER_PROMPT_2))
        );
        assert!(
            final_msgs
                .iter()
                .any(|m| format!("{:?}", m.content).contains(TEST_ASSISTANT_REPLY_2))
        );

        app_reopened.shutdown().await?;
    }

    Ok(())
}

#[tokio::test]
async fn test_unclean_shutdown_orphan_streaming_reconciled_to_interrupted()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempTestDir::new("test-unclean-streaming-reconcile")?;
    let backend = Arc::new(PredictableTestBackend::new());

    let conv_id: ConversationId;

    // Phase 1: Create a conversation and simulate an abrupt crash mid-stream by persisting
    // a node with TurnExecutionStatus::Streaming directly into the store.
    {
        let app = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;
        conv_id = app.create(PresetId::assistant()).await?;

        let redb_store = RedbTrajectoryStore::open(temp_dir.path()).await?;
        let mut tree = redb_store.load_conversation(&conv_id).await?;

        let _u_msg = tree.append_user_message(TEST_ORPHAN_USER_PROMPT.to_owned(), Vec::new())?;
        let a_msg = tree.append_assistant_message(TEST_ORPHAN_ASSISTANT_REPLY.to_owned())?;

        let node = tree.nodes.get_mut(&a_msg).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "assistant node not found in tree",
            )
        })?;
        node.execution_status = Some(TurnExecutionStatus::Streaming);

        redb_store.save_snapshot(&conv_id, &tree).await?;
        // Intentionally do NOT call app.shutdown(), simulating an immediate process termination / crash.
    }

    // Phase 2: Reopen ChatApp. finish_open -> reconcile_conversations_on_open must find
    // the unclosed streaming node, change its status to Interrupted, and update overview index.
    backend.enqueue_reply(TEST_RECOVERY_REPLY)?;
    {
        let app_reopened = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;

        let tree = app_reopened.get_conversation(&conv_id).await?;
        let reconciled_node = tree
            .nodes
            .values()
            .find(|n| format!("{:?}", n.message.content).contains(TEST_ORPHAN_ASSISTANT_REPLY))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "reconciled assistant node not found",
                )
            })?;
        assert_eq!(
            reconciled_node.execution_status,
            Some(TurnExecutionStatus::Interrupted)
        );

        let summaries = app_reopened.conversations(Page::default()).await?;
        let summary = summaries.iter().find(|s| s.id == conv_id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "conversation summary missing after crash recovery",
            )
        })?;
        assert_eq!(summary.live_state, ConversationLiveState::Idle);

        // Verify that a new turn executes cleanly on this recovered conversation.
        let stream = app_reopened
            .send(conv_id.clone(), UserInput::text(TEST_RECOVERY_PROMPT))
            .await?;
        let reply = drain_turn_and_collect_text(stream).await?;
        assert_eq!(reply, TEST_RECOVERY_REPLY);

        app_reopened.shutdown().await?;
    }

    Ok(())
}

#[tokio::test]
async fn test_pending_decision_durability_across_close_reopen_and_resume()
-> Result<(), Box<dyn Error>> {
    let temp_dir = TempTestDir::new("test-decision-durability")?;
    let backend = Arc::new(PredictableTestBackend::new());

    let conv_id: ConversationId;
    let decision = PendingDecisionKind::ToolApproval {
        call_id: TEST_DECISION_CALL_ID.to_owned(),
        tool_name: TEST_DECISION_TOOL_NAME.to_owned(),
        risk_summary: TEST_DECISION_RISK.to_owned(),
    };

    // Phase 1: Create conversation and record a pending decision requiring user authorization.
    {
        let app = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;
        conv_id = app.create(PresetId::assistant()).await?;

        let _summary = app
            .record_pending_decision(&conv_id, decision.clone(), None)
            .await?;

        let summaries = app.conversations(Page::default()).await?;
        let conv_summary = summaries.iter().find(|s| s.id == conv_id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "conversation not found in overview",
            )
        })?;
        assert!(conv_summary.live_state.is_awaiting_decision());
        assert_eq!(conv_summary.unread_badge, UnreadBadgeKind::DecisionRequired);

        app.shutdown().await?;
    }

    // Phase 2: Reopen ChatApp. The pending decision must be restored from durable Redb storage.
    {
        let app_reopened = open_configured_app(temp_dir.path(), Arc::clone(&backend)).await?;

        let summaries = app_reopened.conversations(Page::default()).await?;
        let conv_summary = summaries.iter().find(|s| s.id == conv_id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "conversation summary not found on reopened app",
            )
        })?;
        assert!(conv_summary.live_state.is_awaiting_decision());
        assert_eq!(conv_summary.unread_badge, UnreadBadgeKind::DecisionRequired);

        // Respond to the decision, authorizing execution.
        let _responded = app_reopened
            .respond_to_question(
                &conv_id,
                Some(TEST_DECISION_CALL_ID),
                TEST_ANSWER_CONFIRMATION,
            )
            .await?;

        // Verify the conversation returns to Idle and the decision badge is cleared.
        let after_summaries = app_reopened.conversations(Page::default()).await?;
        let after_summary = after_summaries
            .iter()
            .find(|s| s.id == conv_id)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "conversation summary missing after responding",
                )
            })?;
        assert_eq!(after_summary.live_state, ConversationLiveState::Idle);
        assert_ne!(
            after_summary.unread_badge,
            UnreadBadgeKind::DecisionRequired
        );

        app_reopened.shutdown().await?;
    }

    Ok(())
}

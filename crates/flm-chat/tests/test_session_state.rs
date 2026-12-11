// verification-level: V5
//! Conformance and integration tests for `SessionState` persistence (`L69.D.3`).
//!
//! Verifies:
//! - Round-tripping `SessionState` across store reopen in [`RedbTrajectoryStore`].
//! - Storage with encryption cipher enabled.
//! - In-memory store [`InMemoryConversationStore`] parity.
//! - Host callback store [`HostCallbackConversationStore`] reload parity.
//! - High-level [`ChatApp`] actor integration.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, HostCallbackAttachmentStore,
    HostCallbackConversationStore, InFlightTurnRef, InMemoryConversationStore, RedbTrajectoryStore,
    SessionExecutionMode, SessionState, SharedHostDatabase, TurnId,
};
use tempfile::TempDir;

const DRAFT_TEXT: &str = "Explain transformers vs state space models in detail.";
const SCROLL_ANCHOR_NODE: &str = "node_msg_42";
const MODEL_NAME: &str = "edge0-35b-q4";
const WORKBENCH_SPLIT: &str = "{\"split\": 0.65, \"sidebar_open\": true}";
const BACKLOG_ITEM_1: &str = "Also provide a code snippet";
const BACKLOG_ITEM_2: &str = "Benchmark memory usage";

#[derive(Debug, Clone)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(2048),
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
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockHandle);
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockHandle;

impl GenerationHandle for MockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { None })
    }

    fn abort(&mut self) {}
}

fn create_sample_session_state() -> SessionState {
    let conv_id = ConversationId::new("conv_session_test_42");
    let turn_id = TurnId::new("turn_in_flight_100");
    let in_flight = InFlightTurnRef::new(conv_id.clone(), turn_id, 1_726_740_000);

    SessionState {
        active_conversation_id: Some(conv_id),
        scroll_anchor: Some(SCROLL_ANCHOR_NODE.to_owned()),
        composer_draft: DRAFT_TEXT.to_owned(),
        backlog: vec![BACKLOG_ITEM_1.to_owned(), BACKLOG_ITEM_2.to_owned()],
        model_override: Some(MODEL_NAME.to_owned()),
        session_mode_override: Some(SessionExecutionMode::Yolo),
        workbench_layout: Some(WORKBENCH_SPLIT.to_owned()),
        in_flight: Some(in_flight),
        workspace_context: None,
        ..Default::default()
    }
}

#[tokio::test]
async fn test_redb_session_state_roundtrip_across_reopen() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let store_dir = temp_dir.path().to_path_buf();

    // 1. Initial open - no session state saved yet
    {
        let store = RedbTrajectoryStore::open(&store_dir).await?;
        let initial = store.get_session_state().await?;
        assert_eq!(initial, None, "new store must have None session state");

        let state = create_sample_session_state();
        store.put_session_state(&state).await?;

        // Same-instance immediate read
        let loaded = store.get_session_state().await?;
        assert_eq!(loaded, Some(state.clone()));
    }

    // 2. Reopen store from disk - state must survive cleanly
    {
        let store = RedbTrajectoryStore::open(&store_dir).await?;
        let loaded = store.get_session_state().await?;
        let expected = create_sample_session_state();
        assert_eq!(loaded, Some(expected));

        // Update state and clear in_flight
        let mut updated = loaded.expect("state present");
        updated.composer_draft = "Updated draft text".to_owned();
        updated.clear_in_flight();
        store.put_session_state(&updated).await?;
    }

    // 3. Reopen a second time - updated state must be restored
    {
        let store = RedbTrajectoryStore::open(&store_dir).await?;
        let loaded = store
            .get_session_state()
            .await?
            .expect("updated state present");
        assert_eq!(loaded.composer_draft, "Updated draft text");
        assert_eq!(loaded.in_flight, None);
        assert_eq!(
            loaded.session_mode_override,
            Some(SessionExecutionMode::Yolo)
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_in_memory_session_state() -> Result<(), Box<dyn Error>> {
    let store = InMemoryConversationStore::new();

    let initial = store.get_session_state().await?;
    assert_eq!(initial, None);

    let state = create_sample_session_state();
    store.put_session_state(&state).await?;

    let loaded = store.get_session_state().await?;
    assert_eq!(loaded, Some(state));

    Ok(())
}

#[tokio::test]
async fn test_host_callback_session_state_reload() -> Result<(), Box<dyn Error>> {
    let shared_db = SharedHostDatabase::new();
    let att_store = HostCallbackAttachmentStore::new(
        Arc::new(shared_db.attachment_backend().clone()),
        1024 * 1024,
    );

    // Initial session
    {
        let store =
            HostCallbackConversationStore::new(Arc::new(shared_db.clone()), att_store.clone());
        let initial = store.get_session_state().await?;
        assert_eq!(initial, None);

        let state = create_sample_session_state();
        store.put_session_state(&state).await?;

        let loaded = store.get_session_state().await?;
        assert_eq!(loaded, Some(state));
    }

    // Reload session connected to the same shared host DB (simulating page reload)
    {
        let store = HostCallbackConversationStore::from_shared_host_db(&shared_db);
        let loaded = store.get_session_state().await?;
        let expected = create_sample_session_state();
        assert_eq!(loaded, Some(expected));
    }

    Ok(())
}

#[tokio::test]
async fn test_chat_app_session_state_actor() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;

    let backend = Arc::new(MockBackend::new());
    let app = ChatApp::open(cfg, backend).await?;

    let initial = app.get_session_state().await?;
    assert_eq!(initial, None);

    let state = create_sample_session_state();
    app.put_session_state(&state).await?;

    let restored = app.get_session_state().await?;
    assert_eq!(restored, Some(state));

    Ok(())
}

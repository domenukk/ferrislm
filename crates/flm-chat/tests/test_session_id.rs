// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `SessionId` scoping, branch-forking invariants,
//! `ConfigFingerprint` divergence, and `TokenEvent::Queued` propagation (L28.1–L28.5).
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, BranchId, ConversationId, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, SessionId, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, INITIAL_ROOT_BRANCH_ID, ModelStatus, PresetId,
    UserInput, events::ChatEvent,
};
use flm_common::ConfigFingerprint;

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

#[derive(Debug, Clone)]
struct MockSessionBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl MockSessionBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_response(&self, events: Vec<TokenEvent>) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(events);
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[derive(Debug)]
struct MockSessionHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for MockSessionHandle {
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

impl InferenceBackend for MockSessionBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let rec = Arc::clone(&self.recorded_requests);
        let resp = Arc::clone(&self.responses);
        let aborted = Arc::new(AtomicBool::new(false));

        Box::pin(async move {
            rec.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(req);
            let mut guard = resp
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let events = if guard.is_empty() {
                vec![
                    TokenEvent::Content("Default mock response".to_owned()),
                    TokenEvent::Finish,
                ]
            } else {
                guard.remove(0)
            };

            let handle: Box<dyn GenerationHandle> = Box::new(MockSessionHandle {
                events: events.into_iter(),
                aborted,
            });
            Ok(handle)
        })
    }
}

async fn create_test_app(
    backend: Arc<MockSessionBackend>,
) -> Result<(ChatApp, TempDir), Box<dyn Error>> {
    let tmp = TempDir::new("flm-session-test")?;
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok((app, tmp))
}

#[test]
fn test_session_id_scoped_format_and_properties() {
    let conv_id = ConversationId::new("conv_123");
    let branch_id = BranchId::new("branch_456");
    let fingerprint = ConfigFingerprint::from_raw(0x1234_5678_9abc_def0);

    let session = SessionId::scoped(&conv_id, &branch_id, &fingerprint);
    assert_eq!(session.as_str(), "conv_123:branch_456:123456789abcdef0");
    assert_eq!(session.to_string(), "conv_123:branch_456:123456789abcdef0");
}

#[tokio::test]
async fn test_session_id_multi_turn_same_branch_reuse() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockSessionBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    backend.push_response(vec![
        TokenEvent::Content("Hello turn 1".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Hello turn 2".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Turn 1 message"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let mut stream2 = app
        .send(conv_id.clone(), UserInput::text("Turn 2 message"))
        .await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let requests = backend.recorded_requests();
    let turn_requests: Vec<&GenerateRequest> = requests
        .iter()
        .filter(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id.as_str()))
        })
        .collect();
    assert_eq!(turn_requests.len(), 2);

    let session1 = turn_requests[0]
        .session_id
        .as_ref()
        .ok_or("missing session 1")?;
    let session2 = turn_requests[1]
        .session_id
        .as_ref()
        .ok_or("missing session 2")?;

    assert_eq!(
        session1, session2,
        "same branch turns must share the exact same SessionId"
    );
    assert!(session1.as_str().starts_with(&format!(
        "{}:{}:",
        conv_id.as_str(),
        INITIAL_ROOT_BRANCH_ID
    )));

    Ok(())
}

#[tokio::test]
async fn test_session_id_branch_fork_divergence_edit() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockSessionBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    backend.push_response(vec![
        TokenEvent::Content("Initial response".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Forked branch response".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("First prompt"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let tree = app.get_conversation(&conv_id).await?;
    let target_msg_id = tree.root.ok_or("missing root message")?;

    let mut branch_stream = app
        .edit_and_branch(
            conv_id.clone(),
            target_msg_id,
            "Edited prompt fork".to_owned(),
        )
        .await?;
    while let Some(ev) = branch_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let requests = backend.recorded_requests();
    let turn_requests: Vec<&GenerateRequest> = requests
        .iter()
        .filter(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id.as_str()))
        })
        .collect();
    assert_eq!(turn_requests.len(), 2);

    let session1 = turn_requests[0]
        .session_id
        .as_ref()
        .ok_or("missing session 1")?;
    let session2 = turn_requests[1]
        .session_id
        .as_ref()
        .ok_or("missing session 2")?;

    assert_ne!(
        session1, session2,
        "edit_and_branch must mint a new distinct SessionId (extension-only invariant L28.2)"
    );

    let tree_after = app.get_conversation(&conv_id).await?;
    let active_branch = tree_after.active_branch();
    assert_ne!(active_branch.as_str(), INITIAL_ROOT_BRANCH_ID);
    assert!(session2.as_str().contains(active_branch.as_str()));

    Ok(())
}

#[tokio::test]
async fn test_session_id_branch_fork_divergence_regenerate() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockSessionBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    backend.push_response(vec![
        TokenEvent::Content("Original answer".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Regenerated answer".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut stream1 = app
        .send(conv_id.clone(), UserInput::text("Original question"))
        .await?;
    let mut orig_asst_id = None;
    while let Some(ev) = stream1.next().await {
        if let ChatEvent::TurnStarted { message, .. } = ev {
            orig_asst_id = Some(message);
        }
    }
    let orig_asst = orig_asst_id.ok_or("missing orig asst id")?;

    let mut regen_stream = app.regenerate(conv_id.clone(), orig_asst).await?;
    while let Some(ev) = regen_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let requests = backend.recorded_requests();
    let turn_requests: Vec<&GenerateRequest> = requests
        .iter()
        .filter(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id.as_str()))
        })
        .collect();
    assert_eq!(turn_requests.len(), 2);

    let session1 = turn_requests[0]
        .session_id
        .as_ref()
        .ok_or("missing session 1")?;
    let session2 = turn_requests[1]
        .session_id
        .as_ref()
        .ok_or("missing session 2")?;

    assert_ne!(
        session1, session2,
        "regenerate must mint a new distinct SessionId for the new branch (L28.2)"
    );

    Ok(())
}

#[tokio::test]
async fn test_session_id_fingerprint_divergence() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockSessionBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let custom_preset_id = PresetId::new("custom_coder");
    let mut custom_preset = flm_chat::Preset::default_assistant();
    custom_preset.id = custom_preset_id.clone();
    custom_preset.name = "Custom Coder".to_owned();
    custom_preset.system_prompt = "Focus strictly on code synthesis.".to_owned();
    app.presets().write().await.register(custom_preset);

    let conv_id1 = app.create(PresetId::assistant()).await?;
    let conv_id2 = app.create(custom_preset_id).await?;

    backend.push_response(vec![
        TokenEvent::Content("Assistant reply".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Coder reply".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut stream1 = app
        .send(conv_id1.clone(), UserInput::text("Help me"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let mut stream2 = app
        .send(conv_id2.clone(), UserInput::text("Code this"))
        .await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let requests = backend.recorded_requests();
    let req1 = requests
        .iter()
        .find(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id1.as_str()))
        })
        .ok_or("missing req1")?;
    let req2 = requests
        .iter()
        .find(|r| {
            r.session_id
                .as_deref()
                .is_some_and(|s| s.starts_with(conv_id2.as_str()))
        })
        .ok_or("missing req2")?;

    let sess1 = req1.session_id.as_ref().ok_or("missing sess1")?;
    let sess2 = req2.session_id.as_ref().ok_or("missing sess2")?;

    assert_ne!(sess1, sess2);
    Ok(())
}

#[tokio::test]
async fn test_token_event_queued_propagation() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockSessionBackend::new());
    let (app, _tmp) = create_test_app(Arc::clone(&backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    backend.push_response(vec![
        TokenEvent::Queued {
            queue_position: 3,
            estimated_wait_ms: Some(150),
        },
        TokenEvent::Content("Processed after queue wait".to_owned()),
        TokenEvent::Finish,
    ]);

    let mut stream = app.send(conv_id, UserInput::text("Queued run")).await?;
    let mut queued_received = false;
    let mut observed_position = None;

    while let Some(ev) = stream.next().await {
        if let ChatEvent::Queued { position } = ev {
            queued_received = true;
            observed_position = Some(position);
        }
    }

    assert!(
        queued_received,
        "ChatEvent::Queued must be forwarded through stream"
    );
    assert_eq!(observed_position, Some(3));

    Ok(())
}

// verification-level: V5
//! Integration tests for multi-agent runs, supervisor lifecycle, and priority switching (`docs/agent_core.md` §6, §7).
#![cfg(test)]

use std::{
    error::Error,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelRef, ModelStatus, PresetId, RunPriority, RunSpec,
    RunStatus, SessionExecutionMode, UserInput, events::ChatEvent,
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

#[derive(Debug, Clone)]
struct MockInferenceBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<Vec<TokenEvent>>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
    event_delay_ms: Arc<Mutex<u64>>,
}

impl MockInferenceBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(Vec::new())),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
            event_delay_ms: Arc::new(Mutex::new(0)),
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

    fn set_delay_ms(&self, delay: u64) {
        *self
            .event_delay_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = delay;
    }
}

#[derive(Debug)]
struct MockGenerationHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
    delay_ms: u64,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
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

impl InferenceBackend for MockInferenceBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req);
        let delay_ms = *self
            .event_delay_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut resps = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resp_events = if resps.is_empty() {
            vec![
                TokenEvent::Content("Mock run output ".to_owned()),
                TokenEvent::Content("completed cleanly.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            resps.remove(0)
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
                events: resp_events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
                delay_ms,
            });
            Ok(handle)
        })
    }
}

async fn open_test_app(
    cfg: ChatConfig,
    backend: Arc<MockInferenceBackend>,
) -> Result<ChatApp, Box<dyn Error>> {
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok(app)
}

#[tokio::test]
async fn test_run_lifecycle_start_and_complete() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("test-run-lifecycle")?;
    let cfg = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;
    let branch_id = tree.active_branch().clone();

    let spec = RunSpec::new(
        conv_id.clone(),
        branch_id.clone(),
        ModelRef::new("local", DEFAULT_MODEL_NAME),
        RunPriority::Interactive,
        SessionExecutionMode::Standard,
        None,
    );

    let input = UserInput::text("Hello from agent run!");

    let (run_id, mut stream) = app.start_run(spec.clone(), input).await?;
    assert_ne!(run_id.as_str(), "");

    let mut events = Vec::new();
    while let Some(ev) = stream.next().await {
        events.push(ev);
    }
    assert_ne!(events.len(), 0);

    let snapshot = app.get_run(&run_id).await;
    assert!(snapshot.is_some());
    let snap = snapshot.unwrap();
    assert_eq!(snap.id, run_id);
    assert_eq!(snap.status, RunStatus::Completed);
    assert_eq!(snap.spec.priority, RunPriority::Interactive);
    assert!(snap.completion_tokens > 0);

    let all_runs = app.runs().await;
    assert_eq!(all_runs.len(), 1);
    assert_eq!(all_runs[0].id, run_id);

    Ok(())
}

#[tokio::test]
async fn test_run_cancellation_and_stop() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("test-run-stop")?;
    let cfg = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    backend.set_delay_ms(50);
    backend.push_response(vec![
        TokenEvent::Content("Chunk 1 ".to_owned()),
        TokenEvent::Content("Chunk 2 ".to_owned()),
        TokenEvent::Content("Chunk 3 ".to_owned()),
        TokenEvent::Finish,
    ]);

    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;
    let branch_id = tree.active_branch();

    let spec = RunSpec::standard(conv_id.clone(), branch_id);
    let input = UserInput::text("Long running prompt to stop");

    let (run_id, mut stream) = app.start_run(spec, input).await?;

    let first_ev = stream.next().await;
    assert!(matches!(first_ev, Some(ChatEvent::TurnStarted { .. })));

    let stop_res = app.stop_run(&run_id).await;
    assert!(stop_res.is_ok());

    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let snap = app.get_run(&run_id).await.expect("snapshot exists");
    assert_eq!(snap.status, RunStatus::Stopped);

    Ok(())
}

#[tokio::test]
async fn test_foreground_conversation_priority_switching() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("test-run-foreground")?;
    let cfg = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    backend.set_delay_ms(50);
    let app = Box::pin(open_test_app(cfg, backend)).await?;

    let conv_a = app.create(PresetId::assistant()).await?;
    let conv_b = app.create(PresetId::assistant()).await?;

    app.set_foreground(Some(conv_a.clone())).await;

    let tree_a = app.get_conversation(&conv_a).await?;
    let spec_a = RunSpec::standard(conv_a.clone(), tree_a.active_branch());
    let (run_a, mut stream_a) = app.start_run(spec_a, UserInput::text("Prompt A")).await?;

    let snap_a = app.get_run(&run_a).await.expect("run a snapshot");
    assert_eq!(snap_a.spec.priority, RunPriority::Interactive);

    let tree_b = app.get_conversation(&conv_b).await?;
    let mut spec_b = RunSpec::standard(conv_b.clone(), tree_b.active_branch());
    spec_b.priority = RunPriority::Background;
    let (run_b, mut stream_b) = app.start_run(spec_b, UserInput::text("Prompt B")).await?;

    let snap_b = app.get_run(&run_b).await.expect("run b snapshot");
    assert_eq!(snap_b.spec.priority, RunPriority::Background);

    app.set_foreground(Some(conv_b.clone())).await;

    let switched_snap_b = app.get_run(&run_b).await.expect("run b updated");
    assert_eq!(switched_snap_b.spec.priority, RunPriority::Interactive);

    let switched_snap_a = app.get_run(&run_a).await.expect("run a updated");
    assert_eq!(switched_snap_a.spec.priority, RunPriority::Background);

    while let Some(ev) = stream_a.next().await {
        assert_ne!(ev.event_type(), "");
    }
    while let Some(ev) = stream_b.next().await {
        assert_ne!(ev.event_type(), "");
    }

    Ok(())
}

#[tokio::test]
async fn test_subagent_run_hierarchy() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("test-run-hierarchy")?;
    let cfg = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    let app = Box::pin(open_test_app(cfg, backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;
    let branch_id = tree.active_branch();

    let parent_spec = RunSpec::standard(conv_id.clone(), branch_id.clone());
    let (parent_run_id, mut parent_stream) = app
        .start_run(parent_spec, UserInput::text("Parent request"))
        .await?;

    let child_spec = RunSpec::new(
        conv_id.clone(),
        branch_id,
        ModelRef::new("local", DEFAULT_MODEL_NAME),
        RunPriority::Background,
        SessionExecutionMode::Standard,
        Some(parent_run_id.clone()),
    );
    let (child_run_id, mut child_stream) = app
        .start_run(child_spec, UserInput::text("Child task request"))
        .await?;

    while let Some(ev) = parent_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }
    while let Some(ev) = child_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let children = app.children_of(&parent_run_id).await;
    assert_eq!(children.len(), 1);
    assert_eq!(children[0].id, child_run_id);
    assert_eq!(children[0].spec.parent.as_ref(), Some(&parent_run_id));

    Ok(())
}

#[tokio::test]
async fn test_anonymous_run_bypasses_cache_and_session() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new("test-run-anonymous")?;
    let cfg = ChatConfig::new(temp_dir.path());
    let backend = Arc::new(MockInferenceBackend::new());
    let app = Box::pin(open_test_app(cfg, backend.clone())).await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;

    let spec = RunSpec::new(
        conv_id,
        tree.active_branch(),
        ModelRef::new("local", DEFAULT_MODEL_NAME),
        RunPriority::Background,
        SessionExecutionMode::Anonymous,
        None,
    );

    let (run_id, mut stream) = app
        .start_run(spec, UserInput::text("Anonymous session prompt"))
        .await?;

    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let snap = app.get_run(&run_id).await.expect("snapshot exists");
    assert_eq!(snap.spec.mode, SessionExecutionMode::Anonymous);

    let recorded = backend.recorded_requests();
    assert!(!recorded.is_empty());
    let req = &recorded[0];
    assert_eq!(req.mode, SessionExecutionMode::Anonymous);
    assert!(req.session_id.is_none());

    Ok(())
}

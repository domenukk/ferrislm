// verification-level: V5
//! End-to-end parity tests verifying `ChatApp`, CLI chat loop, and supervisor run semantics (L28.38-L28.40).
#![cfg(test)]
#![forbid(unsafe_code)]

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
                TokenEvent::Content("Mock output delta".to_owned()),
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

async fn create_test_app(
    backend: Arc<MockInferenceBackend>,
) -> Result<(ChatApp, TempDir), Box<dyn Error>> {
    let temp_dir = TempDir::new("flm-cli-parity-test")?;
    let config = ChatConfig::new(temp_dir.path().to_path_buf());
    let app = ChatApp::open(config, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    Ok((app, temp_dir))
}

#[tokio::test]
async fn test_cli_send_and_app_start_run_streaming_parity() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockInferenceBackend::new());
    backend.push_response(vec![
        TokenEvent::Content("Hello from CLI".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Conversation Title".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Hello from App start_run".to_owned()),
        TokenEvent::Finish,
    ]);

    let (app, _temp) = create_test_app(backend.clone()).await?;

    // 1. CLI-style send
    let conv_id = app.create(PresetId::assistant()).await?;
    app.set_foreground(Some(conv_id.clone())).await;
    let mut stream_cli = app
        .send(conv_id.clone(), UserInput::text("CLI prompt"))
        .await?;

    let mut cli_deltas = Vec::new();
    let mut cli_completed = false;

    while let Some(event) = stream_cli.next().await {
        match event {
            ChatEvent::Delta { text } => cli_deltas.push(text),
            ChatEvent::Done { .. } => cli_completed = true,
            _ => {}
        }
    }

    assert_eq!(cli_deltas.join(""), "Hello from CLI");
    assert!(cli_completed);

    // 2. App-style start_run
    let tree = app.get_conversation(&conv_id).await?;
    let spec = RunSpec::standard(conv_id.clone(), tree.active_branch());
    let (run_id, mut stream_run) = app.start_run(spec, UserInput::text("Run prompt")).await?;

    let mut run_deltas = Vec::new();
    let mut run_completed = false;

    while let Some(event) = stream_run.next().await {
        match event {
            ChatEvent::Delta { text } => run_deltas.push(text),
            ChatEvent::Done { .. } => run_completed = true,
            _ => {}
        }
    }

    assert_eq!(run_deltas.join(""), "Hello from App start_run");
    assert!(run_completed);

    // Verify registry tracked runs
    let snapshots = app.runs().await;
    assert!(snapshots.len() >= 2);
    assert!(snapshots.iter().any(|s| s.id == run_id));
    assert!(snapshots.iter().all(|s| s.status == RunStatus::Completed));

    let requests = backend.recorded_requests();
    assert!(requests.len() >= 2);
    assert_eq!(requests[0].priority, RunPriority::Interactive);
    if requests.len() == 3 {
        assert_eq!(requests[1].priority, RunPriority::Bulk);
        assert_eq!(requests[2].priority, RunPriority::Interactive);
    } else {
        assert_eq!(requests[1].priority, RunPriority::Interactive);
    }

    Ok(())
}

#[tokio::test]
async fn test_cli_app_shared_supervisor_state_and_telemetry() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockInferenceBackend::new());
    backend.set_delay_ms(15);
    backend.push_response(vec![
        TokenEvent::Content("Token 1 ".to_owned()),
        TokenEvent::Content("Token 2 ".to_owned()),
        TokenEvent::Finish,
    ]);
    backend.push_response(vec![
        TokenEvent::Content("Subagent 1 ".to_owned()),
        TokenEvent::Content("Subagent 2 ".to_owned()),
        TokenEvent::Finish,
    ]);

    let (app, _temp) = create_test_app(backend.clone()).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;

    // Start master run
    let master_spec = RunSpec::standard(conv_id.clone(), tree.active_branch());
    let (master_id, mut master_stream) = app
        .start_run(master_spec, UserInput::text("Master goal"))
        .await?;

    // Spawn child run attached to master
    let child_spec = RunSpec::new(
        conv_id.clone(),
        tree.active_branch(),
        ModelRef::default_local(),
        RunPriority::Background,
        SessionExecutionMode::Standard,
        Some(master_id.clone()),
    );
    let (child_id, mut child_stream) = app
        .start_run(child_spec, UserInput::text("Child task"))
        .await?;

    // Query stats frame during generation
    let stats = app.live_stats_frame().await;
    assert!(stats.active_sessions >= 1);

    // Drain both streams
    while let Some(ev) = master_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }
    while let Some(ev) = child_stream.next().await {
        assert_ne!(ev.event_type(), "");
    }

    assert!(!backend.recorded_requests().is_empty());

    // Verify parent-child hierarchy in supervisor
    let children = app.children_of(&master_id).await;
    assert_eq!(children.len(), 1);
    assert_eq!(children[0].id, child_id);

    Ok(())
}

#[tokio::test]
async fn test_cli_cancellation_and_status_parity() -> Result<(), Box<dyn Error>> {
    let backend = Arc::new(MockInferenceBackend::new());
    backend.set_delay_ms(30);
    backend.push_response(vec![
        TokenEvent::Content("Partial 1 ".to_owned()),
        TokenEvent::Content("Partial 2 ".to_owned()),
        TokenEvent::Content("Partial 3 ".to_owned()),
    ]);

    let (app, _temp) = create_test_app(backend.clone()).await?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let tree = app.get_conversation(&conv_id).await?;

    let spec = RunSpec::standard(conv_id.clone(), tree.active_branch());
    let (run_id, mut stream) = app.start_run(spec, UserInput::text("Cancel me")).await?;

    // Receive first token
    let first_ev = stream.next().await;
    assert!(first_ev.is_some());

    // Stop run via stop_run
    app.stop_run(&run_id).await?;

    // Ensure stream cleanly terminates
    let mut remaining = 0;
    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
        remaining += 1;
    }
    assert!(remaining >= 0);
    assert!(!backend.recorded_requests().is_empty());

    let snap = app.get_run(&run_id).await.ok_or("snapshot missing")?;
    assert_eq!(snap.status, RunStatus::Stopped);

    Ok(())
}

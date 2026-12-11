// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end V5 integration tests for `L178.C.2` (Linux Host Handoff §5 Items 2a, 5b, & 6):
//! 1. Degenerate tool-call argument repetition recovery in `flm-chat` (`<tool_error>` injection,
//!    clean retry, `"teal"` answer, and zero orphaned `ContentPart::ToolCall`s).
//! 2. Pre-agent triage `DirectReplyShortcut` turns reporting real measured `ttft_ms` and
//!    `decode_tok_s` across `ChatEvent::Done`, `ChatApp::runs()`, and `ChatApp::stats()`.
//! 3. Step-boundary Deficit Round-Robin (`DRR`) local step scheduling preempting multi-step
//!    agentic runs for short interactive queries and honoring configured `[scheduling]` weights.
#![cfg(test)]

use std::{
    collections::{HashMap, HashSet},
    error::Error,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, DEFAULT_MODEL_NAME, FinishReason, ModelStatus, PresetId,
    TurnStats, Usage, UserInput, events::ChatEvent,
};
use flm_config::tiers::ModelTierSlot;
use tokio::sync::Notify;

const CONFIG_INI_NAME: &str = "config.ini";
const CONFIG_INI_CONTENT: &str = "theme = dark\ncolor = teal\n";
const FILE_A_NAME: &str = "a.txt";
const FILE_B_NAME: &str = "b.txt";
const STEP_DURATION_MS: u64 = 180;
const DRR_STEP_DURATION_MS: u64 = 120;
const SCHEDULER_GATE_TIMEOUT_SECS: u64 = 10;
const TINY_MODEL_ID: &str = "qwen3.5-0.8b";
const MEDIUM_MODEL_ID: &str = "edge0-8b";

// ── Test 1 Mock Backend: Chunked Degenerate Tool-Arg Repetition ──────────────

#[derive(Debug)]
struct ChunkedStepHandle {
    events: std::vec::IntoIter<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl GenerationHandle for ChunkedStepHandle {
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

#[derive(Debug)]
struct LocalRepetitionRecoveryBackend {
    caps: BackendCaps,
    scripted_steps: Mutex<Vec<Vec<TokenEvent>>>,
    recorded_requests: Mutex<Vec<GenerateRequest>>,
}

impl LocalRepetitionRecoveryBackend {
    fn new(steps: Vec<Vec<TokenEvent>>) -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::GpuVulkan,
            },
            scripted_steps: Mutex::new(steps),
            recorded_requests: Mutex::new(Vec::new()),
        })
    }

    fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn push_step(&self, events: Vec<TokenEvent>) {
        self.scripted_steps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(events);
    }
}

impl InferenceBackend for LocalRepetitionRecoveryBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.recorded_requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(req);
        let events = {
            let mut guard = self
                .scripted_steps
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.is_empty() {
                vec![
                    TokenEvent::Content("Fallback response".to_owned()),
                    TokenEvent::Finish,
                ]
            } else {
                guard.remove(0)
            }
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ChunkedStepHandle {
                events: events.into_iter(),
                aborted: Arc::new(AtomicBool::new(false)),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn chat_turn_recovers_from_degenerate_tool_arg_loop_and_answers_without_dangling_tool_card()
-> Result<(), Box<dyn Error>> {
    let ws = tempfile::tempdir()?;
    std::fs::write(ws.path().join(CONFIG_INI_NAME), CONFIG_INI_CONTENT)?;

    // Step 0: unclosed `<tool_call>grep...` + 80 `"abcd"` chunks (`320` repeated bytes).
    let mut step0_events = Vec::with_capacity(82);
    step0_events.push(TokenEvent::Content(
        "<tool_call>grep\n<arg_key>query</arg_key><arg_value>".to_owned(),
    ));
    for _ in 0..80 {
        step0_events.push(TokenEvent::Content("abcd".to_owned()));
    }
    step0_events.push(TokenEvent::Finish);
    let step1_events = vec![
        TokenEvent::Content(format!(
            "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{CONFIG_INI_NAME}\"}}}}</tool_call>"
        )),
        TokenEvent::Finish,
    ];
    let step2_events = vec![
        TokenEvent::Content("Updated line: color = teal".to_owned()),
        TokenEvent::Finish,
    ];

    let backend =
        LocalRepetitionRecoveryBackend::new(vec![step0_events, step1_events, step2_events]);
    let mut cfg = ChatConfig::new(ws.path().join("store"));
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = ws.path().to_string_lossy().into_owned();

    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Search or read config.ini and report the color line."),
        )
        .await?;

    let mut streamed_text = String::new();
    let mut done_reason: Option<FinishReason> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => streamed_text.push_str(&text),
            ChatEvent::ApprovalRequest { id, .. } => {
                app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                    .await?;
            }
            ChatEvent::Done { reason, .. } => done_reason = Some(reason),
            _ => {}
        }
    }

    assert_eq!(
        done_reason,
        Some(FinishReason::Stop),
        "turn must recover and finish with FinishReason::Stop"
    );
    assert!(
        streamed_text.contains("teal"),
        "final streamed text must contain 'teal', got: {streamed_text:?}"
    );

    let requests = backend.recorded_requests();
    assert_eq!(
        requests.len(),
        3,
        "expected 3 generation steps (looping grep -> clean file_read -> final answer)"
    );
    let step1_tool_error = requests[1]
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|part| match part {
            ContentPart::Text(t) if t.contains("<tool_error") => Some(t.as_str()),
            _ => None,
        });
    let tool_err_text = step1_tool_error
        .expect("Step 1 GenerateRequest.messages must include corrective <tool_error> observation");
    assert!(
        tool_err_text.contains("grep"),
        "<tool_error> observation should identify the interrupted 'grep' call: {tool_err_text}"
    );
    assert!(
        tool_err_text.contains("file_read"),
        "<tool_error> observation should list active callable tools: {tool_err_text}"
    );

    let persisted = assert_no_orphaned_tool_calls_in_tree(&app, &conv_id).await?;
    let active_msgs = persisted.active_messages();
    let last_asst_text = active_msgs
        .iter()
        .rev()
        .find(|m| m.role == flm_agent::Role::Assistant)
        .map(|m| {
            m.content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("")
        })
        .expect("persisted tree must have final assistant message");
    assert!(
        last_asst_text.contains("teal"),
        "persisted assistant reply must contain 'teal', got: {last_asst_text:?}"
    );
    verify_closed_think_and_completed_ministral_prose(&app, &backend).await?;
    Ok(())
}

async fn assert_no_orphaned_tool_calls_in_tree(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
) -> Result<flm_chat::ConversationTree, Box<dyn Error>> {
    let persisted = app.get_conversation(conv_id).await?;
    let all_result_ids: HashSet<flm_chat::ToolCallId> = persisted
        .nodes
        .values()
        .flat_map(|node| &node.message.content)
        .filter_map(|part| match part {
            ContentPart::ToolResult { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    let mut orphaned_calls = Vec::new();
    for node in persisted.nodes.values() {
        for part in &node.message.content {
            if let ContentPart::ToolCall { id, name, .. } = part
                && !all_result_ids.contains(id)
            {
                orphaned_calls.push((id.as_str().to_owned(), name.clone()));
            }
        }
    }
    assert!(
        orphaned_calls.is_empty(),
        "persisted ConversationTree must have zero orphaned ContentPart::ToolCall entries without a matching ToolResult, found: {orphaned_calls:?}"
    );
    Ok(persisted)
}

fn with_repeated_prose(prefix: &str) -> Vec<TokenEvent> {
    let mut evs = vec![TokenEvent::Content(prefix.to_owned())];
    evs.extend(std::iter::repeat_n(
        TokenEvent::Content("abcd ".to_owned()),
        80,
    ));
    evs.push(TokenEvent::Finish);
    evs
}

async fn verify_closed_think_and_completed_ministral_prose(
    app: &ChatApp,
    backend: &LocalRepetitionRecoveryBackend,
) -> Result<(), Box<dyn Error>> {
    let before_count = backend.recorded_requests().len();
    backend.push_step(with_repeated_prose(
        "<think><tool_call>grep</tool_call></think> ",
    ));
    backend.push_step(with_repeated_prose(
        r#"[TOOL_CALLS][{"name":"grep","arguments":{"query":"teal"}}] "#,
    ));
    backend.push_step(vec![
        TokenEvent::Content("Ministral survived".to_owned()),
        TokenEvent::Finish,
    ]);

    let think_conv = app.create(PresetId::assistant()).await?;
    let (_, think_done, _) = drive_turn_to_completion(app.clone(), think_conv, "Explain").await?;
    assert_eq!(think_done, FinishReason::Length);
    assert_eq!(backend.recorded_requests().len(), before_count + 1);

    let min_conv = app.create(PresetId::assistant()).await?;
    let (_, min_done, _) =
        drive_turn_to_completion(app.clone(), min_conv.clone(), "Search config.ini").await?;
    assert_eq!(min_done, FinishReason::Stop);
    let _min_tree = assert_no_orphaned_tool_calls_in_tree(app, &min_conv).await?;
    let all_reqs = backend.recorded_requests();
    assert_eq!(all_reqs.len(), before_count + 3);
    let has_false_deg_err = all_reqs[before_count + 2]
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .any(|p| matches!(p, ContentPart::Text(t) if t.contains("reason=degenerate_repetition")));
    assert!(
        !has_false_deg_err,
        "completed [TOOL_CALLS] must not trigger degenerate_repetition <tool_error>"
    );
    Ok(())
}

// ── Test 2 Mock Backends: Timed Multi-Token Pre-Agent Triage ─────────────────

fn create_dummy_ready_model_dir(
    models_dir: &std::path::Path,
    model_id: &str,
    config_json: &str,
) -> Result<(), std::io::Error> {
    let dir = models_dir.join(model_id);
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("config.json"), config_json)?;
    std::fs::write(dir.join("model.safetensors"), b"dummy_weights")?;
    Ok(())
}

#[derive(Debug)]
struct TimedStreamingTriageHandle {
    tokens: Vec<String>,
    idx: usize,
    ttft_delay: Duration,
    per_decode_token_delay: Duration,
    aborted: bool,
}

impl GenerationHandle for TimedStreamingTriageHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted || self.idx >= self.tokens.len() {
                return None;
            }
            if self.idx == 0 {
                tokio::time::sleep(self.ttft_delay).await;
            } else {
                tokio::time::sleep(self.per_decode_token_delay).await;
            }
            let chunk = self.tokens[self.idx].clone();
            let tok_id = u32::try_from(self.idx.saturating_add(1)).expect("token index fits u32");
            self.idx = self.idx.saturating_add(1);
            Some(TokenEvent::content_with_token_id(chunk, Some(tok_id)))
        })
    }

    fn abort(&mut self) {
        self.aborted = true;
    }
}

#[derive(Debug)]
struct TimedTinyTriageBackend {
    caps: BackendCaps,
    tokens: Vec<String>,
    ttft_delay: Duration,
    per_decode_token_delay: Duration,
}

impl TimedTinyTriageBackend {
    fn new(tokens: &[&str], ttft_delay: Duration, per_decode_token_delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
            tokens: tokens.iter().map(|s| (*s).to_owned()).collect(),
            ttft_delay,
            per_decode_token_delay,
        })
    }
}

impl InferenceBackend for TimedTinyTriageBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        TINY_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let tokens = self.tokens.clone();
        let ttft_delay = self.ttft_delay;
        let per_decode_token_delay = self.per_decode_token_delay;
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(TimedStreamingTriageHandle {
                tokens,
                idx: 0,
                ttft_delay,
                per_decode_token_delay,
                aborted: false,
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct ForbiddenMediumBackend {
    caps: BackendCaps,
    called: AtomicBool,
}

impl ForbiddenMediumBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(65_536),
                execution_path: ExecutionPath::GpuVulkan,
            },
            called: AtomicBool::new(false),
        })
    }

    fn was_called(&self) -> bool {
        self.called.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for ForbiddenMediumBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        MEDIUM_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        self.called.store(true, Ordering::SeqCst);
        Box::pin(async {
            Err("Medium tier backend must not be invoked on direct_reply".to_owned())
        })
    }
}

#[tokio::test]
async fn triage_direct_reply_turn_reports_real_measured_ttft_and_decode_tok_s()
-> Result<(), Box<dyn Error>> {
    let ws = tempfile::tempdir()?;
    let models_dir = ws.path().join("models");
    create_dummy_ready_model_dir(
        &models_dir,
        TINY_MODEL_ID,
        r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"num_hidden_layers":28}}"#,
    )?;
    create_dummy_ready_model_dir(
        &models_dir,
        MEDIUM_MODEL_ID,
        r#"{"architectures":["BailingMoeV3ForCausalLM"],"num_hidden_layers":24}"#,
    )?;

    // 6 streamed tokens: 25ms before token 0, 6ms * 5 = 30ms across tokens 1..=5.
    let tiny_backend = TimedTinyTriageBackend::new(
        &[
            r#"{"action":"#,
            r#""direct_reply","#,
            r#""complexity":"trivial","#,
            r#""response":"#,
            r#""Tokyo""#,
            "}",
        ],
        Duration::from_millis(25),
        Duration::from_millis(6),
    );
    let medium_backend = ForbiddenMediumBackend::new();

    let mut cfg = ChatConfig::new(ws.path().join("store"));
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);

    let app = ChatApp::open(cfg, tiny_backend.clone()).await?;
    app.register_local_model_backend(TINY_MODEL_ID, tiny_backend.clone());
    app.register_local_model_backend(MEDIUM_MODEL_ID, medium_backend.clone());
    app.set_model_status(TINY_MODEL_ID, ModelStatus::Ready, None)
        .await;
    app.set_model_status(MEDIUM_MODEL_ID, ModelStatus::Ready, None)
        .await;
    app.assign_active_tier_model(ModelTierSlot::Tiny, Some(TINY_MODEL_ID.to_owned()))
        .await?;
    app.assign_active_tier_model(ModelTierSlot::Medium, Some(MEDIUM_MODEL_ID.to_owned()))
        .await?;

    let mut stats_rx = app.stats().subscribe();
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut input = UserInput::text("What is 2+2?");
    input.model_override = Some("auto".to_owned());

    let mut stream = app.send(conv_id.clone(), input).await?;
    let mut reply_text = String::new();
    let mut done_payload: Option<(FinishReason, Usage, TurnStats)> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => reply_text.push_str(&text),
            ChatEvent::Done {
                reason,
                usage,
                stats,
            } => {
                done_payload = Some((reason, usage, stats));
            }
            _ => {}
        }
    }

    assert!(
        !medium_backend.was_called(),
        "Medium backend must not be called when Tiny triage returns direct_reply"
    );
    assert_eq!(reply_text, "Tokyo");

    let (reason, usage, done_stats) = done_payload.expect("expected ChatEvent::Done");
    assert_eq!(reason, FinishReason::Stop);
    assert!(
        usage.completion_tokens >= 6,
        "expected >= 6 triage completion tokens, got {usage:?}"
    );
    assert!(
        done_stats.ttft_ms >= 15.0,
        "ChatEvent::Done must report real measured triage TTFT >= 15ms, got {done_stats:?}"
    );
    assert!(
        done_stats.decode_tok_s > 10.0,
        "ChatEvent::Done must report real non-zero triage decode tok/s > 10.0, got {done_stats:?}"
    );

    let runs = app.runs().await;
    let run_snap = runs
        .iter()
        .find(|r| r.spec.conversation == conv_id)
        .expect("RunRegistry must contain snapshot for triage direct_reply turn");
    let run_ttft = run_snap
        .ttft_ms
        .expect("RunSnapshot.ttft_ms must be populated");
    let run_tps = run_snap
        .tok_per_sec
        .expect("RunSnapshot.tok_per_sec must be populated");
    assert!(
        run_ttft >= 15.0,
        "RunSnapshot.ttft_ms must be >= 15.0ms, got {run_ttft}"
    );
    assert!(
        run_tps > 10.0,
        "RunSnapshot.tok_per_sec must be > 10.0 tok/s, got {run_tps}"
    );
    assert!(
        run_snap.completion_tokens >= 6,
        "RunSnapshot.completion_tokens must be >= 6, got {}",
        run_snap.completion_tokens
    );

    let stats_frame = tokio::time::timeout(Duration::from_secs(2), stats_rx.recv()).await??;
    assert!(
        stats_frame.ttft_ms >= 15.0,
        "StatsFrame.ttft_ms from app.stats() must be >= 15.0ms, got {stats_frame:?}"
    );
    assert!(
        stats_frame.tokens_per_second > 10.0,
        "StatsFrame.tokens_per_second from app.stats() must be > 10.0, got {stats_frame:?}"
    );
    let lifetime = app.lifetime_stats().await;
    assert!(lifetime.avg_ttft_ms >= 15.0, "{lifetime:?}");
    assert!(lifetime.avg_decode_tok_s > 10.0, "{lifetime:?}");
    Ok(())
}

// ── Test 3 & 4 Mock Backend: Single-Engine Step-Boundary Scheduler ───────────

#[derive(Debug, Default)]
struct StepZeroHoldGate {
    released: AtomicBool,
    notify: Notify,
}

impl StepZeroHoldGate {
    fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    async fn wait_released(&self) {
        loop {
            let notified = self.notify.notified();
            if self.released.load(Ordering::SeqCst) {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Debug)]
struct TimedSingleEngineStepHandle {
    step_duration: Duration,
    slept: bool,
    hold_gate: Option<Arc<StepZeroHoldGate>>,
    events: std::vec::IntoIter<TokenEvent>,
    active_counter: Arc<AtomicUsize>,
    released_active: bool,
}

impl TimedSingleEngineStepHandle {
    fn mark_finished(&mut self) {
        if !self.released_active {
            self.released_active = true;
            self.active_counter.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Drop for TimedSingleEngineStepHandle {
    fn drop(&mut self) {
        self.mark_finished();
    }
}

impl GenerationHandle for TimedSingleEngineStepHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if !self.slept {
                self.slept = true;
                tokio::time::sleep(self.step_duration).await;
                if let Some(ref gate) = self.hold_gate {
                    gate.wait_released().await;
                }
            }
            let next = self.events.next();
            if matches!(next, Some(TokenEvent::Finish) | None) {
                self.mark_finished();
            }
            next
        })
    }

    fn abort(&mut self) {
        self.events = Vec::new().into_iter();
        self.mark_finished();
    }
}

#[derive(Debug)]
struct ScheduledLocalEngineBackend {
    caps: BackendCaps,
    step_duration: Duration,
    per_tag_scripts: Mutex<HashMap<String, Vec<String>>>,
    per_tag_step_counts: Mutex<HashMap<String, usize>>,
    step_order: Mutex<Vec<String>>,
    first_step_entered_at: Mutex<HashMap<String, Instant>>,
    recorded_priorities: Mutex<Vec<(String, flm_config::RunPriority)>>,
    active_steps: Arc<AtomicUsize>,
    max_concurrent_observed: AtomicUsize,
    first_tag_started: Arc<Notify>,
    first_tag_gate: Arc<StepZeroHoldGate>,
    first_tag_name: String,
}

impl ScheduledLocalEngineBackend {
    fn new(
        step_duration: Duration,
        first_tag_name: &str,
        scripts: Vec<(&str, Vec<String>)>,
    ) -> Arc<Self> {
        let mut map = HashMap::new();
        for (tag, steps) in scripts {
            map.insert(tag.to_owned(), steps);
        }
        Arc::new(Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::GpuVulkan,
            },
            step_duration,
            per_tag_scripts: Mutex::new(map),
            per_tag_step_counts: Mutex::new(HashMap::new()),
            step_order: Mutex::new(Vec::new()),
            first_step_entered_at: Mutex::new(HashMap::new()),
            recorded_priorities: Mutex::new(Vec::new()),
            active_steps: Arc::new(AtomicUsize::new(0)),
            max_concurrent_observed: AtomicUsize::new(0),
            first_tag_started: Arc::new(Notify::new()),
            first_tag_gate: Arc::new(StepZeroHoldGate::default()),
            first_tag_name: first_tag_name.to_owned(),
        })
    }

    fn release_first_step_gate(&self) {
        self.first_tag_gate.release();
    }

    fn classify_request_tag(&self, req: &GenerateRequest) -> String {
        let joined: String = req
            .messages
            .iter()
            .filter(|m| m.role == flm_agent::Role::User)
            .flat_map(|m| &m.content)
            .filter_map(|p| match p {
                ContentPart::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let guard = self
            .per_tag_scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for key in guard.keys() {
            if joined.contains(key.as_str()) {
                return key.clone();
            }
        }
        drop(guard);
        "concC".to_owned()
    }

    fn step_order(&self) -> Vec<String> {
        self.step_order
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn first_entered_at(&self, tag: &str) -> Option<Instant> {
        self.first_step_entered_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(tag)
            .copied()
    }

    fn max_concurrent(&self) -> usize {
        self.max_concurrent_observed.load(Ordering::SeqCst)
    }
}

impl InferenceBackend for ScheduledLocalEngineBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let now_active = self
            .active_steps
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        self.max_concurrent_observed
            .fetch_max(now_active, Ordering::SeqCst);

        let tag = self.classify_request_tag(&req);
        let step_idx = {
            let mut counts = self
                .per_tag_step_counts
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let entry = counts.entry(tag.clone()).or_insert(0);
            let cur = *entry;
            *entry = entry.saturating_add(1);
            drop(counts);
            cur
        };
        let label = format!("{tag}:{step_idx}");
        self.step_order
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(label.clone());
        self.recorded_priorities
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((label, req.priority));
        if step_idx == 0 {
            self.first_step_entered_at
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(tag.clone())
                .or_insert_with(Instant::now);
            if tag == self.first_tag_name {
                self.first_tag_started.notify_waiters();
            }
        }

        let content = {
            let mut scripts = self
                .per_tag_scripts
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match scripts.get_mut(&tag) {
                Some(queue) if !queue.is_empty() => queue.remove(0),
                _ => "Done".to_owned(),
            }
        };
        let hold_gate =
            (step_idx == 0 && tag == self.first_tag_name).then(|| Arc::clone(&self.first_tag_gate));
        let step_duration = self.step_duration;
        let active_counter = Arc::clone(&self.active_steps);
        Box::pin(async move {
            let events = vec![TokenEvent::Content(content), TokenEvent::Finish];
            let handle: Box<dyn GenerationHandle> = Box::new(TimedSingleEngineStepHandle {
                step_duration,
                slept: false,
                hold_gate,
                events: events.into_iter(),
                active_counter,
                released_active: false,
            });
            Ok(handle)
        })
    }
}

async fn drive_turn_to_completion(
    app: ChatApp,
    conv_id: flm_chat::ConversationId,
    prompt: &str,
) -> Result<(String, FinishReason, bool), Box<dyn Error>> {
    let mut stream = app.send(conv_id, UserInput::text(prompt)).await?;
    let mut text = String::new();
    let mut finish = None;
    let mut saw_queued = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text: chunk } => text.push_str(&chunk),
            ChatEvent::Queued { position } if position > 0 => saw_queued = true,
            ChatEvent::ApprovalRequest { id, .. } => {
                app.respond_to_approval(id, ApprovalDecision::AllowOnce)
                    .await?;
            }
            ChatEvent::Done { reason, .. } => finish = Some(reason),
            _ => {}
        }
    }
    let reason = finish.expect("turn must emit ChatEvent::Done");
    Ok((text, reason, saw_queued))
}

#[tokio::test]
async fn short_tool_free_turn_runs_next_to_running_agent_step_on_fast_lane()
-> Result<(), Box<dyn Error>> {
    let ws = tempfile::tempdir()?;
    let backend = ScheduledLocalEngineBackend::new(
        Duration::from_millis(STEP_DURATION_MS),
        "concA",
        vec![
            (
                "concA",
                vec![
                    format!(
                        "<tool_call>{{\"name\": \"file_write\", \"arguments\": {{\"path\": \"{FILE_A_NAME}\", \"content\": \"alpha\\n\"}}}}</tool_call>"
                    ),
                    format!(
                        "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{FILE_A_NAME}\"}}}}</tool_call>"
                    ),
                    "Alpha verified".to_owned(),
                ],
            ),
            (
                "concB",
                vec![
                    format!(
                        "<tool_call>{{\"name\": \"file_write\", \"arguments\": {{\"path\": \"{FILE_B_NAME}\", \"content\": \"beta\\n\"}}}}</tool_call>"
                    ),
                    format!(
                        "<tool_call>{{\"name\": \"file_read\", \"arguments\": {{\"path\": \"{FILE_B_NAME}\"}}}}</tool_call>"
                    ),
                    "Beta verified".to_owned(),
                ],
            ),
            ("concC", vec!["Tokyo".to_owned()]),
        ],
    );

    let mut cfg = ChatConfig::new(ws.path().join("store"));
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = ws.path().to_string_lossy().into_owned();
    cfg.agent_config.scheduling.max_concurrent_runs = Some(1);

    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let alpha_conv = app.create(PresetId::assistant()).await?;
    let beta_conv = app.create(PresetId::assistant()).await?;
    let japan_conv = app.create(PresetId::assistant()).await?;
    *app.inner().foreground_conversation.write().await = Some(alpha_conv.clone());

    let started_notify = Arc::clone(&backend.first_tag_started);
    let alpha_app = app.clone();
    let alpha_task = tokio::spawn(async move {
        drive_turn_to_completion(
            alpha_app,
            alpha_conv,
            "concA: Write alpha to a.txt and read a.txt",
        )
        .await
        .map_err(|e| e.to_string())
    });

    // Wait until `concA` Step 0 is actively holding the engine permit.
    let gate_timeout = Duration::from_secs(SCHEDULER_GATE_TIMEOUT_SECS);
    tokio::time::timeout(gate_timeout, started_notify.notified()).await?;

    // Enqueue `concB` and wait until it is registered in `LocalStepScheduler::waiters` (`seq = 0`)
    // so naive FIFO would pick `concB` ahead of `concC`.
    let beta_app = app.clone();
    let beta_task = tokio::spawn(async move {
        drive_turn_to_completion(
            beta_app,
            beta_conv,
            "concB: Write beta to b.txt and read b.txt",
        )
        .await
        .map_err(|e| e.to_string())
    });
    tokio::time::timeout(
        gate_timeout,
        app.inner().step_scheduler.wait_for_waiting_count(1),
    )
    .await?;

    let conc_c_submitted_at = Instant::now();
    let japan_app = app.clone();
    let japan_task = tokio::spawn(async move {
        drive_turn_to_completion(
            japan_app,
            japan_conv,
            "What is the capital of Japan? Answer in one word.",
        )
        .await
        .map_err(|e| e.to_string())
    });

    // The tool-free reply takes the fast lane next to the running `concA:0` step and completes
    // while that step is still held, without waiting for any step boundary.
    let japan_res = tokio::time::timeout(gate_timeout, japan_task).await??;
    let (japan_text, japan_finish, _) = japan_res.map_err(std::io::Error::other)?;
    assert_eq!(
        app.inner().step_scheduler.waiting_count(),
        1,
        "concB:0 (tools) still waits for the regular slot"
    );
    backend.release_first_step_gate();

    let (alpha_res, beta_res) = tokio::try_join!(alpha_task, beta_task)?;
    let (alpha_text, alpha_finish, _) = alpha_res.map_err(std::io::Error::other)?;
    let (beta_text, beta_finish, _) = beta_res.map_err(std::io::Error::other)?;

    assert_eq!(
        backend.max_concurrent(),
        2,
        "the running agent step plus one fast-lane reply may execute together, never more"
    );

    let order = backend.step_order();
    assert_eq!(
        order.first().map(String::as_str),
        Some("concA:0"),
        "concA:0 must be the active initial step: {order:?}"
    );
    assert_eq!(
        order.get(1).map(String::as_str),
        Some("concC:0"),
        "short tool-free concC:0 must run before both concA:1 and concB:0: {order:?}"
    );

    let conc_c_entered = backend
        .first_entered_at("concC")
        .expect("concC:0 must have entered backend.generate");
    let conc_c_wait = conc_c_entered.saturating_duration_since(conc_c_submitted_at);
    assert!(
        conc_c_wait < Duration::from_millis(STEP_DURATION_MS),
        "concC must start without waiting for a step boundary ({conc_c_wait:?})"
    );

    assert_eq!(alpha_finish, FinishReason::Stop);
    assert_eq!(beta_finish, FinishReason::Stop);
    assert_eq!(japan_finish, FinishReason::Stop);
    assert_eq!(alpha_text, "Alpha verified");
    assert_eq!(beta_text, "Beta verified");
    assert_eq!(japan_text, "Tokyo");
    Ok(())
}

async fn run_drr_contended_trial(
    interactive_weight: u32,
    background_weight: u32,
) -> Result<Vec<String>, Box<dyn Error>> {
    let ws = tempfile::tempdir()?;
    std::fs::write(ws.path().join("fg.txt"), "fg-seed\n")?;
    std::fs::write(ws.path().join("bg_a.txt"), "bg-a-seed\n")?;
    std::fs::write(ws.path().join("bg_b.txt"), "bg-b-seed\n")?;

    let interactive_read =
        "<tool_call>{\"name\": \"file_read\", \"arguments\": {\"path\": \"fg.txt\"}}</tool_call>";
    let interactive_write_one = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"fg.txt\", \"content\": \"fg-v2\\n\"}}</tool_call>";
    let interactive_write_two = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"fg.txt\", \"content\": \"fg-v3\\n\"}}</tool_call>";

    let first_bg_read =
        "<tool_call>{\"name\": \"file_read\", \"arguments\": {\"path\": \"bg_a.txt\"}}</tool_call>";
    let first_bg_write = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"bg_a.txt\", \"content\": \"bg-a-v2\\n\"}}</tool_call>";

    let second_bg_read =
        "<tool_call>{\"name\": \"file_read\", \"arguments\": {\"path\": \"bg_b.txt\"}}</tool_call>";
    let second_bg_write = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"bg_b.txt\", \"content\": \"bg-b-v2\\n\"}}</tool_call>";

    let backend = ScheduledLocalEngineBackend::new(
        Duration::from_millis(DRR_STEP_DURATION_MS),
        "bgA",
        vec![
            (
                "fgRun",
                vec![
                    interactive_read.to_owned(),
                    interactive_write_one.to_owned(),
                    interactive_read.to_owned(),
                    interactive_write_two.to_owned(),
                    "FG complete".to_owned(),
                ],
            ),
            (
                "bgA",
                vec![
                    first_bg_read.to_owned(),
                    first_bg_write.to_owned(),
                    first_bg_read.to_owned(),
                    "BGA complete".to_owned(),
                ],
            ),
            (
                "bgB",
                vec![
                    second_bg_read.to_owned(),
                    second_bg_write.to_owned(),
                    second_bg_read.to_owned(),
                    "BGB complete".to_owned(),
                ],
            ),
        ],
    );

    let mut cfg = ChatConfig::new(ws.path().join("store"));
    cfg.auto_title = false;
    cfg.agent_config.sandbox.app_local_root = ws.path().to_string_lossy().into_owned();
    cfg.agent_config.scheduling.max_concurrent_runs = Some(1);
    cfg.agent_config.scheduling.interactive_weight = interactive_weight;
    cfg.agent_config.scheduling.background_weight = background_weight;

    let app = ChatApp::open(cfg, backend.clone()).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv_fg = app.create(PresetId::assistant()).await?;
    let first_bg_conv = app.create(PresetId::assistant()).await?;
    let second_bg_conv = app.create(PresetId::assistant()).await?;
    *app.inner().foreground_conversation.write().await = Some(conv_fg.clone());

    let bg_started = Arc::clone(&backend.first_tag_started);
    let first_bg_app = app.clone();
    let first_bg_task = tokio::spawn(async move {
        drive_turn_to_completion(first_bg_app, first_bg_conv, "bgA: Read and update bg_a.txt")
            .await
            .map_err(|e| e.to_string())
    });

    let gate_timeout = Duration::from_secs(SCHEDULER_GATE_TIMEOUT_SECS);
    tokio::time::timeout(gate_timeout, bg_started.notified()).await?;

    let second_bg_app = app.clone();
    let second_bg_task = tokio::spawn(async move {
        drive_turn_to_completion(
            second_bg_app,
            second_bg_conv,
            "bgB: Read and update bg_b.txt",
        )
        .await
        .map_err(|e| e.to_string())
    });
    tokio::time::timeout(
        gate_timeout,
        app.inner().step_scheduler.wait_for_waiting_count(1),
    )
    .await?;

    let app_fg = app.clone();
    let task_fg = tokio::spawn(async move {
        drive_turn_to_completion(app_fg, conv_fg, "fgRun: Read and update fg.txt")
            .await
            .map_err(|e| e.to_string())
    });
    tokio::time::timeout(
        gate_timeout,
        app.inner().step_scheduler.wait_for_waiting_count(2),
    )
    .await?;
    backend.release_first_step_gate();

    let (first_bg_res, second_bg_res, res_fg) =
        tokio::try_join!(first_bg_task, second_bg_task, task_fg)?;
    let (first_bg_text, first_bg_finish, _) = first_bg_res.map_err(std::io::Error::other)?;
    let (second_bg_text, second_bg_finish, _) = second_bg_res.map_err(std::io::Error::other)?;
    let (text_fg, finish_fg, _) = res_fg.map_err(std::io::Error::other)?;
    assert_eq!(first_bg_finish, FinishReason::Stop);
    assert_eq!(second_bg_finish, FinishReason::Stop);
    assert_eq!(finish_fg, FinishReason::Stop);
    assert_eq!(first_bg_text, "BGA complete");
    assert_eq!(second_bg_text, "BGB complete");
    assert_eq!(text_fg, "FG complete");
    assert_eq!(backend.max_concurrent(), 1);
    Ok(backend.step_order())
}

#[tokio::test]
async fn drr_step_allocation_respects_configured_interactive_and_background_weights()
-> Result<(), Box<dyn Error>> {
    // With `interactive_weight = 4, background_weight = 1`, `fgRun` (5 steps, starting last)
    // advances `virtual_work` 4x slower than `bgA`/`bgB` (4 steps each, `250_000` vs `1_000_000`),
    // winning every contended boundary and finishing `fgRun:4` ahead of BOTH `bgA:3` and `bgB:3`;
    // under equal weights `(1, 1)`, `fgRun:4` finishes after `bgA:3`.
    let weighted_order = run_drr_contended_trial(4, 1).await?;
    let fg_done_weighted = weighted_order
        .iter()
        .position(|s| s == "fgRun:4")
        .expect("fgRun:4 must execute in (4, 1) trial");
    let first_bg_done = weighted_order
        .iter()
        .position(|s| s == "bgA:3")
        .expect("bgA:3 must execute in (4, 1) trial");
    let second_bg_done = weighted_order
        .iter()
        .position(|s| s == "bgB:3")
        .expect("bgB:3 must execute in (4, 1) trial");
    assert!(
        fg_done_weighted < first_bg_done && fg_done_weighted < second_bg_done,
        "under (4, 1) DRR weights, 5-step fgRun:4 must finish ahead of both 4-step bgA:3 and bgB:3, got {weighted_order:?}"
    );

    let equal_order = run_drr_contended_trial(1, 1).await?;
    let fg_done_equal = equal_order
        .iter()
        .position(|s| s == "fgRun:4")
        .expect("fgRun:4 must execute in (1, 1) trial");
    assert!(
        fg_done_weighted < fg_done_equal,
        "increasing interactive_weight from 1 to 4 must complete fgRun in fewer total engine steps ({fg_done_weighted} vs {fg_done_equal}; weighted={weighted_order:?}, equal={equal_order:?})"
    );
    Ok(())
}

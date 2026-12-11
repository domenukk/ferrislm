// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L83.B.5`: Wire `SubagentSupervisor::spawn_subagent` to
//! `RadixKvCache::fork_snapshot` & `SessionRegistryYieldHandler`.
//!
//! Verifies:
//! 1. Spawning 2 parallel subagents from `ChatApp` produces `prefix_cache_fork_hits >= 2`
//!    (zero re-prefill of Zone 0).
//! 2. Parent session flips to `SessionTier::YieldedToChildren` during child execution.
//! 3. Parent session restores to its baseline tier upon subagent completion.
//! 4. Multi-child RAII nesting in `ParentYieldGuard` maintains `YieldedToChildren` until
//!    all child guards have dropped.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, subagent::SubagentSpawnRequest,
};
use flm_chat::{ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus};
use flm_runtime::{SessionId, SessionRegistryYieldHandler, SessionState, SessionTier};
use tokio::sync::Notify;

const TEST_PARENT_SESSION_ID: &str = "conv_test_parent_42";
const TEST_ZONE0_TOKENS: [u32; 8] = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008];
const SUBAGENT_A_ROLE: &str = "SecurityAuditor";
const SUBAGENT_B_ROLE: &str = "HygieneAuditor";
const SUBAGENT_A_PROMPT: &str = "Verify GPU memory barriers and lock safety.";
const SUBAGENT_B_PROMPT: &str = "Audit crate dependencies and dead code paths.";
const MODEL_TIER_NAME: &str = "fast";
const MAX_STEPS: u32 = 1;
const SPAWN_TIMESTAMP_MS: u64 = 1_700_000_000_000;
const WAIT_POLL_INTERVAL_MS: u64 = 10;
const MAX_POLL_ATTEMPTS: usize = 3000;

fn create_test_session_state() -> SessionState {
    let spec = flm_testkit::TinyModelSpec::default();
    let config = flm_runtime::ModelConfig::from_json_str(&spec.config_json_string())
        .expect("valid test model config");
    SessionState::from_config(&config)
}

#[derive(Debug)]
struct SynchronizedMockGenHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for SynchronizedMockGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct SynchronizedMockBackend {
    caps: BackendCaps,
    active_children: AtomicUsize,
    entered_children: AtomicUsize,
    resume_flag: Arc<AtomicBool>,
    resume_notify: Arc<Notify>,
}

impl SynchronizedMockBackend {
    fn new(resume_notify: Arc<Notify>, resume_flag: Arc<AtomicBool>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            active_children: AtomicUsize::new(0),
            entered_children: AtomicUsize::new(0),
            resume_flag,
            resume_notify,
        }
    }
}

impl InferenceBackend for SynchronizedMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let is_subagent = req.messages.iter().any(|m| {
            m.content.iter().any(|p| match p {
                flm_agent::ContentPart::Text(t) => t.contains("<subagent_identity>"),
                _ => false,
            })
        });

        if is_subagent {
            self.active_children.fetch_add(1, Ordering::SeqCst);
            self.entered_children.fetch_add(1, Ordering::SeqCst);
            let resume = Arc::clone(&self.resume_notify);
            let flag = Arc::clone(&self.resume_flag);

            Box::pin(async move {
                while !flag.load(Ordering::SeqCst) {
                    resume.notified().await;
                }
                let mut events = VecDeque::new();
                events.push_back(TokenEvent::Content("SUBAGENT_TASK_COMPLETE".to_owned()));
                events.push_back(TokenEvent::Finish);
                let handle: Box<dyn GenerationHandle> =
                    Box::new(SynchronizedMockGenHandle { events });
                Ok(handle)
            })
        } else {
            Box::pin(async move {
                let mut events = VecDeque::new();
                events.push_back(TokenEvent::Content("PARENT_RESPONSE".to_owned()));
                events.push_back(TokenEvent::Finish);
                let handle: Box<dyn GenerationHandle> =
                    Box::new(SynchronizedMockGenHandle { events });
                Ok(handle)
            })
        }
    }
}

#[tokio::test]
async fn test_subagent_prefix_fork_and_yield_wiring() {
    let dir = tempfile::tempdir().expect("tempdir should be created");
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    cfg.agent_config.sandbox.app_local_root = dir.path().to_string_lossy().into_owned();

    let resume_notify = Arc::new(Notify::new());
    let resume_flag = Arc::new(AtomicBool::new(false));
    let backend_inner = Arc::new(SynchronizedMockBackend::new(
        Arc::clone(&resume_notify),
        Arc::clone(&resume_flag),
    ));
    let backend: Arc<dyn InferenceBackend> = backend_inner.clone();

    let app = ChatApp::open(cfg, backend)
        .await
        .expect("ChatApp::open should succeed");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let parent_sid = SessionId::new(TEST_PARENT_SESSION_ID);
    let mut parent_state = create_test_session_state();
    parent_state.token_history = TEST_ZONE0_TOKENS.to_vec();
    let parent_logits = vec![0.0_f32; 16];

    // Seed the parent session into SessionRegistry in Hot tier
    {
        let mut reg = app.session_registry().lock().expect("lock registry");
        reg.insert_or_update(&parent_sid, parent_state, parent_logits);
        let tier = reg.get(&parent_sid).expect("parent entry exists").tier();
        let hits = reg.prefix_cache_fork_hits();
        drop(reg);
        assert_eq!(
            tier,
            SessionTier::Hot,
            "Parent session must initialize in Hot tier"
        );
        assert_eq!(hits, 0, "Initial prefix_cache_fork_hits must be 0");
    }

    let runtime = &app.inner().execution_context.runtime;
    let supervisor = &app.inner().execution_context.subagent_supervisor;

    // Spawn Subagent 1
    let (_task_1, _sub_1, _tok_1, _prompt_1) = supervisor.spawn_subagent(
        runtime,
        SubagentSpawnRequest {
            parent_run_id: TEST_PARENT_SESSION_ID.to_owned(),
            prompt: SUBAGENT_A_PROMPT.to_owned(),
            role: SUBAGENT_A_ROLE.to_owned(),
            model_tier: MODEL_TIER_NAME.into(),
            max_steps: MAX_STEPS,
            parent_task_id: None,
            started_at_ms: SPAWN_TIMESTAMP_MS,
        },
    );

    // Spawn Subagent 2 in parallel
    let (_task_2, _sub_2, _tok_2, _prompt_2) = supervisor.spawn_subagent(
        runtime,
        SubagentSpawnRequest {
            parent_run_id: TEST_PARENT_SESSION_ID.to_owned(),
            prompt: SUBAGENT_B_PROMPT.to_owned(),
            role: SUBAGENT_B_ROLE.to_owned(),
            model_tier: MODEL_TIER_NAME.into(),
            max_steps: MAX_STEPS,
            parent_task_id: None,
            started_at_ms: SPAWN_TIMESTAMP_MS + 10,
        },
    );

    // Wait until both subagents enter execution and pause on the notification
    let mut attempts = 0;
    while backend_inner.entered_children.load(Ordering::SeqCst) < 2 {
        tokio::time::sleep(Duration::from_millis(WAIT_POLL_INTERVAL_MS)).await;
        attempts += 1;
        assert!(
            attempts < MAX_POLL_ATTEMPTS,
            "Timed out waiting for 2 child subagents to enter execution"
        );
    }

    // 1. Verify that during child execution:
    //    - Parent session has flipped to YieldedToChildren
    //    - prefix_cache_fork_hits >= 2 (zero re-prefill of Zone 0)
    let (parent_tier, fork_hits) = {
        let reg = app.session_registry().lock().expect("lock registry");
        let parent_tier = reg
            .get(&parent_sid)
            .expect("parent session must still exist in registry")
            .tier();
        (parent_tier, reg.prefix_cache_fork_hits())
    };
    assert_eq!(
        parent_tier,
        SessionTier::YieldedToChildren,
        "Parent session must flip to YieldedToChildren while children execute"
    );
    assert!(
        fork_hits >= 2,
        "Spawning 2 subagents must produce prefix_cache_fork_hits >= 2, got {fork_hits}"
    );

    // Release the waiting child subagents so they can finish
    resume_flag.store(true, Ordering::SeqCst);
    resume_notify.notify_waiters();

    // Wait for parent session to restore to Hot tier after children complete
    let mut restored = false;
    for _ in 0..MAX_POLL_ATTEMPTS {
        tokio::time::sleep(Duration::from_millis(WAIT_POLL_INTERVAL_MS)).await;
        let reg = app.session_registry().lock().expect("lock registry");
        if let Some(entry) = reg.get(&parent_sid)
            && entry.tier() == SessionTier::Hot
        {
            restored = true;
            break;
        }
    }
    assert!(
        restored,
        "Parent session must restore to Hot tier after all children conclude"
    );

    // Final verification: prefix cache fork hits retained
    let final_fork_hits = app
        .session_registry()
        .lock()
        .expect("lock registry")
        .prefix_cache_fork_hits();
    assert!(
        final_fork_hits >= 2,
        "Final prefix_cache_fork_hits must remain >= 2, got {final_fork_hits}"
    );
}

#[test]
fn test_parent_yield_guard_raii_nesting_and_tier_restoration() {
    let registry = Arc::new(Mutex::new(flm_runtime::SessionRegistry::default()));
    let yield_handler = SessionRegistryYieldHandler::new(Arc::clone(&registry));

    let parent_sid = SessionId::new("session_parent_raii_test");
    let mut parent_state = create_test_session_state();
    parent_state.token_history = vec![1, 2, 3, 4];
    let parent_logits = vec![0.0_f32; 8];

    // Seed parent entry
    {
        let mut reg = registry.lock().expect("lock registry");
        reg.insert_or_update(&parent_sid, parent_state, parent_logits);
        let tier = reg.get(&parent_sid).expect("parent exists").tier();
        drop(reg);
        assert_eq!(tier, SessionTier::Hot);
    }

    // First child yields parent
    let guard_1 = yield_handler.demote_parent(&parent_sid);
    let tier_1 = registry
        .lock()
        .expect("lock registry")
        .get(&parent_sid)
        .expect("parent exists")
        .tier();
    assert_eq!(
        tier_1,
        SessionTier::YieldedToChildren,
        "Parent tier must be YieldedToChildren after child 1 demotion"
    );

    // Second child yields parent concurrently
    let guard_2 = yield_handler.demote_parent(&parent_sid);
    let tier_2 = registry
        .lock()
        .expect("lock registry")
        .get(&parent_sid)
        .expect("parent exists")
        .tier();
    assert_eq!(
        tier_2,
        SessionTier::YieldedToChildren,
        "Parent tier must stay YieldedToChildren under concurrent child 2"
    );

    // Child 1 concludes: guard 1 dropped
    drop(guard_1);
    let tier_after_drop1 = registry
        .lock()
        .expect("lock registry")
        .get(&parent_sid)
        .expect("parent exists")
        .tier();
    assert_eq!(
        tier_after_drop1,
        SessionTier::YieldedToChildren,
        "Parent tier must remain YieldedToChildren while child 2 guard is alive"
    );

    // Child 2 concludes: guard 2 dropped
    drop(guard_2);
    let tier_after_drop2 = registry
        .lock()
        .expect("lock registry")
        .get(&parent_sid)
        .expect("parent exists")
        .tier();
    assert_eq!(
        tier_after_drop2,
        SessionTier::Hot,
        "Parent tier must restore to Hot once all child guards have dropped"
    );
}

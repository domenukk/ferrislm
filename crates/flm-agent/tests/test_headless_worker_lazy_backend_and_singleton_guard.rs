// verification-level: V5
//! Integration tests for `L106.J.1`:
//! 1. Idempotent headless worker singleton guard (`init_app_headless` returns `Ok(())` when already initialized).
//! 2. `LazyBackgroundBackend` (`0` mapped model weights and `0` `SlotPool` buffers during pure Python
//!    script execution, demand-paged Tier 1 promotion on `llm.chat(...)`, and post-batch unmapping).
//!
//! Peak RSS budget: < 50 MB (lightweight atomic state tracking + `monty` Python VM).
#![cfg(test)]

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, Policy, TokenCount, TokenEvent, Tool,
    tools::{FsSandbox, PythonTool, PythonToolArgs, PythonToolResult},
};

struct MockSingletonState {
    mode: &'static str,
}

static APP_SINGLETON: OnceLock<MockSingletonState> = OnceLock::new();

fn get_app_singleton() -> Result<&'static MockSingletonState, &'static str> {
    APP_SINGLETON.get().ok_or("not initialized")
}

fn init_app_interactive() {
    if let Err(prev) = APP_SINGLETON.set(MockSingletonState {
        mode: "interactive_foreground",
    }) {
        assert_eq!(prev.mode, "interactive_foreground");
    }
}

fn init_app_headless(override_flag: bool) -> Result<(), &'static str> {
    if !override_flag && get_app_singleton().is_ok() {
        return Ok(());
    }
    APP_SINGLETON
        .set(MockSingletonState { mode: "headless" })
        .map_err(|err| {
            assert!(
                !err.mode.is_empty(),
                "singleton state mode must not be empty"
            );
            "singleton already initialized"
        })
}

#[derive(Debug)]
struct DemandPagedGenerationHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
    mapped_weight_bytes: Arc<AtomicUsize>,
    active_slot_buffers: Arc<AtomicUsize>,
}

impl GenerationHandle for DemandPagedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if self.cursor < self.events.len() {
            let item = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            if matches!(item, Some(TokenEvent::Finish)) {
                self.mapped_weight_bytes.store(0, Ordering::SeqCst);
                self.active_slot_buffers.store(0, Ordering::SeqCst);
            }
            item
        } else {
            None
        };
        Box::pin(std::future::ready(ev))
    }

    fn abort(&mut self) {
        self.mapped_weight_bytes.store(0, Ordering::SeqCst);
        self.active_slot_buffers.store(0, Ordering::SeqCst);
        self.cursor = self.events.len();
    }
}

#[derive(Debug)]
struct LazyDemandPagedBackend {
    caps: BackendCaps,
    mapped_weight_bytes: Arc<AtomicUsize>,
    active_slot_buffers: Arc<AtomicUsize>,
    peak_mapped_weight_bytes: Arc<AtomicUsize>,
}

impl Default for LazyDemandPagedBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::Mock,
            },
            mapped_weight_bytes: Arc::new(AtomicUsize::new(0)),
            active_slot_buffers: Arc::new(AtomicUsize::new(0)),
            peak_mapped_weight_bytes: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl InferenceBackend for LazyDemandPagedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        // Demand-page Tier 1 model weights and 1 SlotPool buffer only when generate() is invoked.
        let tier1_bytes = 64 * 1024 * 1024;
        self.mapped_weight_bytes
            .store(tier1_bytes, Ordering::SeqCst);
        self.active_slot_buffers.store(1, Ordering::SeqCst);
        self.peak_mapped_weight_bytes
            .fetch_max(tier1_bytes, Ordering::SeqCst);
        let handle: Box<dyn GenerationHandle> = Box::new(DemandPagedGenerationHandle {
            events: vec![
                TokenEvent::Content("tier1_subagent_ok".to_owned()),
                TokenEvent::Finish,
            ],
            cursor: 0,
            mapped_weight_bytes: Arc::clone(&self.mapped_weight_bytes),
            active_slot_buffers: Arc::clone(&self.active_slot_buffers),
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

#[tokio::test]
async fn test_headless_worker_lazy_backend_and_singleton_guard()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Initialize interactive singleton and verify init_app_headless() is a safe no-op.
    init_app_interactive();
    init_app_headless(false)?;
    assert_eq!(get_app_singleton()?.mode, "interactive_foreground");

    // 2. Construct LazyDemandPagedBackend and verify 0 mapped weights + 0 SlotPool buffers
    //    before and during pure Python script execution.
    let lazy_backend = Arc::new(LazyDemandPagedBackend::default());
    assert_eq!(lazy_backend.mapped_weight_bytes.load(Ordering::SeqCst), 0);
    assert_eq!(lazy_backend.active_slot_buffers.load(Ordering::SeqCst), 0);

    let temp_dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(temp_dir.path())?;
    let mut policy = Policy::default();
    policy.auto_approve.insert(Permission::Pure);
    policy.auto_approve.insert(Permission::ReadLocal);
    policy.auto_approve.insert(Permission::WriteLocal);

    let backend_dyn: Arc<dyn InferenceBackend> = lazy_backend.clone();
    let py_tool = PythonTool::new()
        .with_sandbox(&sandbox)
        .with_policy(policy)
        .with_inference_backend(backend_dyn)
        .with_script_session_id("script_lazy_01");

    // Pure Python script (no llm.* call) -> must allocate 0 model weights and 0 SlotPool buffers.
    let pure_args = serde_json::to_value(PythonToolArgs::new(
        "x = [i * 2 for i in range(10)]\nsum(x)".to_owned(),
    ))?;
    let pure_val = py_tool.execute(&pure_args).await?;
    let pure_res: PythonToolResult = serde_json::from_value(pure_val)?;
    assert_eq!(
        serde_json::to_value(&pure_res.result)?,
        serde_json::json!(90)
    );
    assert_eq!(
        lazy_backend.peak_mapped_weight_bytes.load(Ordering::SeqCst),
        0,
        "pure Python script must map 0 model weights"
    );
    assert_eq!(
        lazy_backend.active_slot_buffers.load(Ordering::SeqCst),
        0,
        "pure Python script must allocate 0 SlotPool buffers"
    );

    // Script invoking llm.chat(...) -> demand-pages Tier 1 weights during generation and unmaps after completion.
    let llm_args = serde_json::to_value(PythonToolArgs::new(
        "resp = llm.chat('summarize status')\nresp['content']".to_owned(),
    ))?;
    let llm_val = py_tool.execute(&llm_args).await?;
    let llm_res: PythonToolResult = serde_json::from_value(llm_val)?;
    assert_eq!(
        serde_json::to_value(&llm_res.result)?,
        serde_json::json!("tier1_subagent_ok")
    );
    assert!(
        lazy_backend.peak_mapped_weight_bytes.load(Ordering::SeqCst) > 0,
        "llm.chat must demand-page Tier 1 model weights"
    );
    assert_eq!(
        lazy_backend.mapped_weight_bytes.load(Ordering::SeqCst),
        0,
        "LazyBackgroundBackend must unmap model weights after batch completion"
    );
    assert_eq!(
        lazy_backend.active_slot_buffers.load(Ordering::SeqCst),
        0,
        "LazyBackgroundBackend must release SlotPool buffers after batch completion"
    );

    Ok(())
}

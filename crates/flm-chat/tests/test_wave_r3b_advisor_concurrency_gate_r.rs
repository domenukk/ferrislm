// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3-B Gate R verification suite for `AdvisorConsultationTracker` (`[P1-1]`):
//! 1. Concurrent `conv_A` and `conv_B` chat turns maintain independent `0..=3` advisor budgets
//!    (`conv_B` starting never resets `conv_A`'s counter, and `/advisor ask` never wipes an active turn).
//! 2. `4` parallel `consult_advisor` invocations in a single step atomically reserve slots before
//!    calling the backend so at most `3` reach the backend and the `4`th immediately fails with
//!    `MAX_ADVISOR_CONSULTATIONS_PER_TURN`.
//! 3. Aborting or panicking a chat turn cleans up its turn guard via `Drop` and never bricks
//!    subsequent standalone `AgentLoop` runs.
#![cfg(test)]

use std::{
    collections::VecDeque,
    error::Error,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AgentLoop, BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Policy, TokenCount, TokenEvent, Tool as _, ToolRegistry,
    WorkspaceContext,
    tools::{
        AdvisorConsultationTracker, ConsultAdvisorTool, MAX_ADVISOR_CONSULTATIONS_PER_TURN,
        TOOL_NAME_CONSULT_ADVISOR,
    },
};
use flm_chat::{ChatApp, ChatConfig, ChatEvent, UserInput, types::PresetId};
use serde_json::json;

const ADVISOR_MODEL_ID: &str = "advisor-frontier-35b";
const WORKER_MODEL_ID: &str = "worker-local-4b";

#[derive(Debug)]
struct PacedAdvisorBackend {
    calls: AtomicUsize,
    delay: Duration,
}

#[derive(Debug)]
struct SingleTextStream {
    text: Option<String>,
    finished: bool,
}

impl GenerationHandle for SingleTextStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if let Some(t) = self.text.take() {
            Some(TokenEvent::Content(t))
        } else if !self.finished {
            self.finished = true;
            Some(TokenEvent::Finish)
        } else {
            None
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.text = None;
        self.finished = true;
    }
}

impl InferenceBackend for PacedAdvisorBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: BackendCaps = BackendCaps {
            supports_reasoning: true,
            supports_tools: false,
            max_context_length: TokenCount::new(32_768),
            execution_path: ExecutionPath::Mock,
        };
        &CAPS
    }

    fn model_id(&self) -> &str {
        ADVISOR_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let delay = self.delay;
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let handle: Box<dyn GenerationHandle> = Box::new(SingleTextStream {
                text: Some(format!("Structured advisor guidance #{idx}.")),
                finished: false,
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct ScriptedStepWorkerBackend {
    steps: Mutex<VecDeque<String>>,
    step_delay: Duration,
}

impl ScriptedStepWorkerBackend {
    fn new(steps: Vec<String>, step_delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            steps: Mutex::new(steps.into()),
            step_delay,
        })
    }
}

impl InferenceBackend for ScriptedStepWorkerBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: BackendCaps = BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(32_768),
            execution_path: ExecutionPath::Mock,
        };
        &CAPS
    }

    fn model_id(&self) -> &str {
        WORKER_MODEL_ID
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let next_text = self
            .steps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| "Final synthesized worker answer.".to_owned());
        let delay = self.step_delay;
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let handle: Box<dyn GenerationHandle> = Box::new(SingleTextStream {
                text: Some(next_text),
                finished: false,
            });
            Ok(handle)
        })
    }
}

fn single_consult_tool_call(q: &str) -> String {
    format!(
        "<tool_call>{{\"name\":\"{TOOL_NAME_CONSULT_ADVISOR}\",\"arguments\":{{\"question\":\"{q}\"}}}}</tool_call>"
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_r_p1_1_four_parallel_consult_advisor_calls_cap_strictly_at_three_without_toctou() {
    let tracker = Arc::new(AdvisorConsultationTracker::new());
    tracker.set_advisor_model(Some(ADVISOR_MODEL_ID.to_owned()));
    let backend = Arc::new(PacedAdvisorBackend {
        calls: AtomicUsize::new(0),
        delay: Duration::from_millis(20),
    });
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let backend_for_res = Arc::clone(&backend);
    let barrier_for_res = Arc::clone(&barrier);
    tracker.set_backend_resolver(Some(Arc::new(move |_selector: &str| {
        // Synchronize all 4 parallel calls inside backend_resolver to expose any TOCTOU window
        // between slot-check and slot-increment!
        let _wait = barrier_for_res.wait();
        let dyn_b: Arc<dyn InferenceBackend> = backend_for_res.clone();
        Ok((ADVISOR_MODEL_ID.to_owned(), dyn_b))
    })));

    let tool = ConsultAdvisorTool::new(Arc::clone(&tracker));
    let mut handles = Vec::new();
    for idx in 0..4 {
        let t = tool.clone();
        handles.push(tokio::spawn(async move {
            t.execute(&json!({
                "question": format!("Parallel concurrency question #{idx}")
            }))
            .await
        }));
    }

    let mut outcomes = Vec::new();
    for h in handles {
        outcomes.push(h.await.expect("join parallel consult_advisor task"));
    }
    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for outcome in &outcomes {
        match outcome {
            Ok(_val) => ok_count += 1,
            Err(_err) => err_count += 1,
        }
    }

    assert_eq!(
        ok_count,
        usize::from(MAX_ADVISOR_CONSULTATIONS_PER_TURN),
        "at most 3 of 4 parallel consult_advisor calls may succeed"
    );
    assert_eq!(err_count, 1, "4th parallel call must be rejected");
    assert_eq!(
        backend.calls.load(Ordering::SeqCst),
        usize::from(MAX_ADVISOR_CONSULTATIONS_PER_TURN),
        "TOCTOU check: advisor backend itself must NEVER be invoked a 4th time"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p1_1_concurrent_chat_turns_and_advisor_ask_isolate_counters_and_panic_never_bricks_agent_loop()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let worker = ScriptedStepWorkerBackend::new(
        vec![
            single_consult_tool_call("convA step 1"),
            single_consult_tool_call("convA step 2"),
            single_consult_tool_call("convB step 1"),
            single_consult_tool_call("convA step 3"),
            single_consult_tool_call("convA step 4 must fail"),
            "Done A".to_owned(),
            "Done B".to_owned(),
        ],
        Duration::from_millis(25),
    );
    let advisor_backend = Arc::new(PacedAdvisorBackend {
        calls: AtomicUsize::new(0),
        delay: Duration::from_millis(20),
    });
    let advisor_dyn: Arc<dyn InferenceBackend> = advisor_backend.clone();

    let mut chat_cfg = ChatConfig::new(dir.path());
    chat_cfg.auto_title = false;
    let worker_dyn: Arc<dyn InferenceBackend> = worker;
    let app = Arc::new(ChatApp::open(chat_cfg, worker_dyn).await?);
    app.set_model_status(WORKER_MODEL_ID, flm_chat::ModelStatus::Ready, None)
        .await;
    app.set_model_status("edge0-8b", flm_chat::ModelStatus::Ready, None)
        .await;
    app.inner()
        .backend_router
        .register_local_model_backend(ADVISOR_MODEL_ID, Arc::clone(&advisor_dyn));

    let conv_a = app.create(PresetId::assistant()).await?;
    let conv_b = app.create(PresetId::assistant()).await?;
    let _cfg_a = app
        .execute_slash_command(&conv_a, &format!("/advisor {ADVISOR_MODEL_ID}"))
        .await?;
    let _cfg_b = app
        .execute_slash_command(&conv_b, &format!("/advisor {ADVISOR_MODEL_ID}"))
        .await?;

    let mut stream_a = app
        .send(conv_a.clone(), UserInput::text("Audit architecture A"))
        .await?;

    let mut a_tool_results: Vec<(bool, String)> = Vec::new();
    let mut started_b_and_ask = false;
    let mut b_handle = None;

    while let Some(ev) = stream_a.next().await {
        if let ChatEvent::ToolResult { ok, preview, .. } = ev {
            a_tool_results.push((ok, preview));
            if a_tool_results.len() == 2 && !started_b_and_ask {
                started_b_and_ask = true;
                let app_for_b = Arc::clone(&app);
                let conv_b_clone = conv_b.clone();
                b_handle = Some(tokio::spawn(async move {
                    let mut stream_b = app_for_b
                        .send(conv_b_clone, UserInput::text("Audit architecture B"))
                        .await
                        .expect("send B");
                    let mut b_ok = 0usize;
                    while let Some(ev_b) = stream_b.next().await {
                        if let ChatEvent::ToolResult { ok: true, .. } = ev_b {
                            b_ok += 1;
                        }
                        if matches!(ev_b, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
                            break;
                        }
                    }
                    b_ok
                }));
                let ask_out = app
                    .execute_slash_command(&conv_a, "/advisor ask Does one-shot clobber conv_A?")
                    .await?;
                assert!(
                    format!("{ask_out:?}").contains("Structured advisor guidance"),
                    "/advisor ask must succeed in its own isolated scope"
                );
            }
        } else if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
            break;
        }
    }

    if let Some(bh) = b_handle {
        let b_succeeded = bh.await?;
        assert!(b_succeeded >= 1, "conv_B must execute its own advisor call");
    }

    assert!(
        a_tool_results.len() >= 4,
        "conv_A expected 4 tool results, got: {a_tool_results:?}"
    );
    assert!(a_tool_results[0].0 && a_tool_results[1].0 && a_tool_results[2].0);
    assert!(
        !a_tool_results[3].0
            && a_tool_results[3]
                .1
                .contains("MAX_ADVISOR_CONSULTATIONS_PER_TURN"),
        "conv_A's 4th advisor call MUST fail with MAX_ADVISOR_CONSULTATIONS_PER_TURN even after conv_B started and /advisor ask ran! Got: {:?}",
        a_tool_results[3]
    );

    // 3. Simulate a panicked chat turn and verify standalone `AgentLoop` runs are NEVER bricked!
    let shared_tracker = Arc::clone(&app.inner().execution_context.advisor_tracker);
    shared_tracker.set_backend(advisor_dyn);

    let tracker_for_panic = Arc::clone(&shared_tracker);
    let panic_join = tokio::spawn(async move {
        tracker_for_panic.begin_chat_turn("turn_panicked_leak_test");
        panic!("simulated mid-turn panic");
    })
    .await;
    assert!(
        panic_join.is_err(),
        "simulated turn task panicked as expected"
    );

    let ws_dir = tempfile::tempdir()?;
    for run_idx in 1..=2 {
        let loop_worker = ScriptedStepWorkerBackend::new(
            vec![
                single_consult_tool_call(&format!("standalone run {run_idx} c1")),
                single_consult_tool_call(&format!("standalone run {run_idx} c2")),
                single_consult_tool_call(&format!("standalone run {run_idx} c3")),
                format!("Completed standalone run {run_idx}"),
            ],
            Duration::ZERO,
        );
        let mut reg = ToolRegistry::new(Policy::default_desktop());
        reg.set_workspace_context(flm_agent::SharedWorkspaceContext::new(
            WorkspaceContext::new(ws_dir.path())?,
        ));
        reg.register(ConsultAdvisorTool::new(Arc::clone(&shared_tracker)))?;
        let agent_loop = AgentLoop::new(reg);
        let messages = vec![flm_agent::Message::user(format!(
            "Run standalone loop {run_idx}"
        ))];
        let out = agent_loop.run(&*loop_worker, messages).await;
        let final_reply = out
            .messages
            .last()
            .map_or_else(String::new, flm_agent::Message::content_text);
        assert!(
            final_reply.contains(&format!("Completed standalone run {run_idx}")),
            "Standalone AgentLoop run {run_idx} must complete all 3 consultations cleanly after panicked chat turn, got messages: {:?}",
            out.messages
        );
    }

    Ok(())
}

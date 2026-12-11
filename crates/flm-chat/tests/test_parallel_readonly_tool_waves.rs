// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L83.D.1`: Parallel Read-Only Tool Wave Execution (`ToolExecutor::partition_waves`)
//! in `flm-chat::turn_exec`.
//!
//! Verifies that 4 concurrent `SideEffectClass::ReadOnly` (`Permission::ReadLocal`) tools each
//! sleeping `150ms` complete their wave in `< 300ms` wall-clock time while a subsequent
//! `SideEffectClass::Mutating` (`Permission::WriteLocal`) tool waits for the read-only wave barrier,
//! and `ContentPart::ToolResult` entries are recorded in deterministic call order.
#![cfg(test)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, Tool, ToolFuture,
    ToolName, ToolSpec,
    inbox::executor::{SideEffectClass, ToolExecutor},
};
use flm_chat::{ChatApp, ChatConfig, UserInput, types::PresetId};
use tempfile::tempdir;

const READ_SLEEP_MS: u64 = 150;
const MAX_WAVE_WALL_CLOCK_MS: u128 = 300;

#[derive(Debug)]
struct WaveMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for WaveMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct WaveBackend {
    caps: BackendCaps,
    step: AtomicUsize,
}

impl WaveBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            step: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for WaveBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let cur = self.step.fetch_add(1, Ordering::SeqCst);
        let text = if cur == 0 {
            concat!(
                r#"<tool_call>{"id":"call_r1","name":"wave_read_1","arguments":{}}</tool_call>"#,
                r#"<tool_call>{"id":"call_r2","name":"wave_read_2","arguments":{}}</tool_call>"#,
                r#"<tool_call>{"id":"call_r3","name":"wave_read_3","arguments":{}}</tool_call>"#,
                r#"<tool_call>{"id":"call_r4","name":"wave_read_4","arguments":{}}</tool_call>"#,
                r#"<tool_call>{"id":"call_mut","name":"wave_mutate_after","arguments":{}}</tool_call>"#
            )
            .to_owned()
        } else {
            "Completed parallel read-only wave and serial mutation.".to_owned()
        };
        let events = vec![TokenEvent::Content(text), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(WaveMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct SlowReadOnlyTool {
    spec: ToolSpec,
    completed_reads: Arc<AtomicUsize>,
    wave_start: Arc<Mutex<Option<Instant>>>,
    wave_end: Arc<Mutex<Option<Instant>>>,
}

impl SlowReadOnlyTool {
    fn new(
        name: &str,
        completed_reads: Arc<AtomicUsize>,
        wave_start: Arc<Mutex<Option<Instant>>>,
        wave_end: Arc<Mutex<Option<Instant>>>,
    ) -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new(name),
                "Read-only tool sleeping 150ms",
                serde_json::json!({ "type": "object", "properties": {} }),
            ),
            completed_reads,
            wave_start,
            wave_end,
        }
    }
}

impl Tool for SlowReadOnlyTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        let name = self.spec.name.as_str().to_owned();
        let completed_reads = Arc::clone(&self.completed_reads);
        let wave_start = Arc::clone(&self.wave_start);
        let wave_end = Arc::clone(&self.wave_end);
        Box::pin(async move {
            {
                let mut guard = wave_start.lock().expect("wave_start lock");
                if guard.is_none() {
                    *guard = Some(Instant::now());
                }
            }
            tokio::time::sleep(Duration::from_millis(READ_SLEEP_MS)).await;
            completed_reads.fetch_add(1, Ordering::SeqCst);
            {
                let mut guard = wave_end.lock().expect("wave_end lock");
                *guard = Some(Instant::now());
            }
            Ok(serde_json::Value::String(format!("ok:{name}")))
        })
    }
}

#[derive(Debug)]
struct BarrierMutatingTool {
    spec: ToolSpec,
    completed_reads: Arc<AtomicUsize>,
    reads_at_mutate_start: Arc<AtomicUsize>,
}

impl BarrierMutatingTool {
    fn new(completed_reads: Arc<AtomicUsize>, reads_at_mutate_start: Arc<AtomicUsize>) -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("wave_mutate_after"),
                "Mutating tool that must run after all 4 read-only tools complete",
                serde_json::json!({ "type": "object", "properties": {} }),
            ),
            completed_reads,
            reads_at_mutate_start,
        }
    }
}

impl Tool for BarrierMutatingTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        let completed = self.completed_reads.load(Ordering::SeqCst);
        self.reads_at_mutate_start
            .store(completed, Ordering::SeqCst);
        Box::pin(async move {
            Ok(serde_json::Value::String(format!(
                "mutated_after_{completed}_reads"
            )))
        })
    }
}

#[tokio::test]
async fn test_four_readonly_tools_run_in_parallel_wave_before_mutating_barrier() {
    let dir = tempdir().expect("tempdir");
    let backend = Arc::new(WaveBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open ChatApp");

    let completed_reads = Arc::new(AtomicUsize::new(0));
    let reads_at_mutate_start = Arc::new(AtomicUsize::new(0));
    let wave_start = Arc::new(Mutex::new(None));
    let wave_end = Arc::new(Mutex::new(None));

    {
        let mut reg = (*app.tools()).clone();
        for name in ["wave_read_1", "wave_read_2", "wave_read_3", "wave_read_4"] {
            let _prev = reg.register_or_replace(Arc::new(SlowReadOnlyTool::new(
                name,
                Arc::clone(&completed_reads),
                Arc::clone(&wave_start),
                Arc::clone(&wave_end),
            )));
        }
        let _prev_mut = reg.register_or_replace(Arc::new(BarrierMutatingTool::new(
            Arc::clone(&completed_reads),
            Arc::clone(&reads_at_mutate_start),
        )));
        let mut guard = app.inner().tools.write().expect("write tools lock");
        *guard = Arc::new(reg);
    }

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );
    // Grant WriteLocal for wave_mutate_after so it runs without interactive approval parking
    {
        let mut policy = app.policy().write().await;
        let _grant = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("wave_mutate_after"),
            Permission::WriteLocal,
        );
    }

    // Verify ToolExecutor::partition_waves directly partitions into [ReadOnly(4), Mutating(1)]
    let sample_calls = vec![
        flm_agent::ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_r1"),
            name: "wave_read_1".to_owned(),
            arguments: serde_json::json!({}),
            arguments_raw: String::new(),
            index: 0,
            was_repaired: false,
        },
        flm_agent::ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_r2"),
            name: "wave_read_2".to_owned(),
            arguments: serde_json::json!({}),
            arguments_raw: String::new(),
            index: 1,
            was_repaired: false,
        },
        flm_agent::ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_r3"),
            name: "wave_read_3".to_owned(),
            arguments: serde_json::json!({}),
            arguments_raw: String::new(),
            index: 2,
            was_repaired: false,
        },
        flm_agent::ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_r4"),
            name: "wave_read_4".to_owned(),
            arguments: serde_json::json!({}),
            arguments_raw: String::new(),
            index: 3,
            was_repaired: false,
        },
        flm_agent::ParsedToolCall {
            id: flm_agent::ToolCallId::new("call_mut"),
            name: "wave_mutate_after".to_owned(),
            arguments: serde_json::json!({}),
            arguments_raw: String::new(),
            index: 4,
            was_repaired: false,
        },
    ];
    let waves = ToolExecutor::partition_waves(&app.tools(), &sample_calls);
    assert_eq!(waves.len(), 2);
    assert!(waves[0].is_parallel_read_only);
    assert_eq!(waves[0].calls.len(), 4);
    assert_eq!(waves[0].calls[0].1, SideEffectClass::ReadOnly);
    assert!(!waves[1].is_parallel_read_only);
    assert_eq!(waves[1].calls.len(), 1);
    assert_eq!(waves[1].calls[0].1, SideEffectClass::Mutating);

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Run 4 read tools and 1 mutating tool"),
        )
        .await
        .expect("send turn");
    while stream.next().await.is_some() {}

    let start_t = wave_start.lock().expect("lock").expect("wave started");
    let end_t = wave_end.lock().expect("lock").expect("wave ended");
    let wave_elapsed_ms = end_t.duration_since(start_t).as_millis();
    assert!(
        wave_elapsed_ms < MAX_WAVE_WALL_CLOCK_MS,
        "4 concurrent 150ms ReadOnly tools must complete in < 300ms (took {wave_elapsed_ms}ms)"
    );
    assert_eq!(
        reads_at_mutate_start.load(Ordering::SeqCst),
        4,
        "SideEffectClass::Mutating tool must wait for the 4-call ReadOnly wave barrier to finish"
    );

    // Verify deterministic call-order ToolResult recording in ConversationTree
    let tree = app.get_conversation(&conv_id).await.expect("load tree");
    let mut recorded_ids = Vec::new();
    let mut recorded_outputs = Vec::new();
    for msg in tree.active_messages() {
        for part in msg.content {
            if let ContentPart::ToolResult { id, output, .. } = part {
                recorded_ids.push(id.as_str().to_owned());
                recorded_outputs.push(output);
            }
        }
    }
    assert_eq!(
        recorded_ids,
        vec!["call_r1", "call_r2", "call_r3", "call_r4", "call_mut"],
        "explicit tool call IDs must be preserved in deterministic call order"
    );
    assert_eq!(
        recorded_outputs,
        vec![
            "ok:wave_read_1",
            "ok:wave_read_2",
            "ok:wave_read_3",
            "ok:wave_read_4",
            "mutated_after_4_reads"
        ]
    );
}

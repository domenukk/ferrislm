// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.D.1`: Parent-Linked Subagent Spawning from `monty` Python Scripts
//! (`tools.spawn_subagent`) as `AsyncTaskKind::Subagent` Children.
#![cfg(test)]

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    AgentInbox, AgentInboxMessage, AsyncToolRuntime, BackendCaps, DurableOrchestrator,
    ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    ManageTasksTool, NextEventFuture, Permission, Policy, PythonTool, SpawnSubagentTool,
    TimerWheelService, TokenCount, TokenEvent, Tool, ToolRegistry,
    durable::{AsyncTaskId, AsyncTaskKind, DurableAsyncTaskState},
};

const OWNER_RUN_ID: &str = "run_l73_d1";
const SUBAGENT_MOCK_DELAY: Duration = Duration::from_secs(15);
const MAX_CONTEXT_LENGTH_MOCK: TokenCount = TokenCount::new(8192);

#[derive(Debug)]
struct MockGenHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
    delay: Duration,
}

impl GenerationHandle for MockGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let delay = self.delay;
        let event = if self.cursor < self.events.len() {
            let ev = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            ev
        } else {
            None
        };
        Box::pin(async move {
            if delay > Duration::ZERO {
                tokio::time::sleep(delay).await;
            }
            event
        })
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

#[derive(Debug)]
struct DelayedBackend {
    caps: BackendCaps,
    delay: Duration,
}

impl DelayedBackend {
    const fn new(delay: Duration) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: MAX_CONTEXT_LENGTH_MOCK,
                execution_path: ExecutionPath::Mock,
            },
            delay,
        }
    }
}

impl InferenceBackend for DelayedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let handle: Box<dyn GenerationHandle> = Box::new(MockGenHandle {
            events: vec![
                TokenEvent::Content("analysis step 1".to_owned()),
                TokenEvent::Finish,
            ],
            cursor: 0,
            delay: self.delay,
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

#[tokio::test]
async fn test_python_spawn_subagent_registers_parent_linked_children_and_cascades_cancel() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let wheel = TimerWheelService::new(inbox.clone());

    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);

    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed.clone())
        .with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    spawn_tool
        .execution_context()
        .set_backend(Arc::new(DelayedBackend::new(SUBAGENT_MOCK_DELAY)));
    let manage_tool = ManageTasksTool::new(runtime.clone(), wheel);

    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(spawn_tool)
        .expect("register spawn_subagent");
    registry
        .register(manage_tool.clone())
        .expect("register manage_tasks");

    let mut py_tool = PythonTool::new().with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    py_tool.sync_from_registry(&registry);

    // Run a Python script that spawns two subagents (sequential + list comprehension batch)
    // and inspects their parent_task_id and task_id handles.
    let code = r#"
sub1 = tools.spawn_subagent(prompt="Summarize module A", role="researcher", model_tier="compact", max_steps=8)
sub2 = tools.spawn_subagent(prompt="Audit module B", role="verifier", model_tier="compact", max_steps=12)
print("parent=" + str(sub1["parent_task_id"]) + " sub1=" + str(sub1["task_id"]) + " sub2=" + str(sub2["task_id"]))
"#;
    let out = py_tool
        .execute(&serde_json::json!({ "code": code }))
        .await
        .expect("execute python script with spawn_subagent");
    let stdout = out
        .get("stdout")
        .and_then(serde_json::Value::as_str)
        .expect("stdout string");
    assert!(
        stdout.contains("parent=task_"),
        "expected parent task_id in stdout: {stdout}"
    );

    // Query `manage_tasks(action="list")` and verify both subagents appear as `AsyncTaskKind::Subagent`
    // children linked to the Python script's `AsyncTaskId`.
    let list_val = manage_tool
        .execute(&serde_json::json!({
            "action": "list",
            "filter": "all"
        }))
        .await
        .expect("manage_tasks list");
    let rows = list_val
        .get("tasks")
        .and_then(serde_json::Value::as_array)
        .expect("tasks array");
    assert_eq!(
        rows.len(),
        3,
        "expected 1 parent Python task + 2 child Subagent tasks"
    );

    let parent_row = rows
        .iter()
        .find(|r| r.get("kind").and_then(serde_json::Value::as_str) == Some("tool_call"))
        .expect("parent Python task row");
    let parent_id_str = parent_row
        .get("task_id")
        .and_then(serde_json::Value::as_str)
        .expect("parent task_id")
        .to_owned();
    let parent_task_id = AsyncTaskId::parse(&parent_id_str).expect("parse parent AsyncTaskId");

    let child_rows: Vec<&serde_json::Value> = rows
        .iter()
        .filter(|r| r.get("kind").and_then(serde_json::Value::as_str) == Some("subagent"))
        .collect();
    assert_eq!(
        child_rows.len(),
        2,
        "expected 2 subagent rows in manage_tasks(list)"
    );
    for child in &child_rows {
        assert_eq!(
            child
                .get("parent_task_id")
                .and_then(serde_json::Value::as_str),
            Some(parent_id_str.as_str()),
            "child subagent must report parent_task_id == Python script's AsyncTaskId"
        );
    }

    // Also verify underlying DurableAsyncTaskRecord entries have AsyncTaskKind::Subagent and parent == Some(parent_task_id).
    let runtime_tasks = runtime.list_tasks();
    let subagent_records: Vec<_> = runtime_tasks
        .iter()
        .filter(|r| matches!(r.kind, AsyncTaskKind::Subagent { .. }))
        .collect();
    assert_eq!(subagent_records.len(), 2);
    for sub_rec in &subagent_records {
        assert_eq!(sub_rec.parent(), Some(parent_task_id));
        assert!(matches!(sub_rec.state, DurableAsyncTaskState::Running));
    }

    // Cancel the parent Python task and verify cascading cancellation aborts both child subagents
    // and delivers terminal Cancelled messages for the parent and both children to AgentInbox.
    let cancelled = runtime.cancel_task(parent_task_id.as_str(), 1_700_000_050_000);
    assert!(cancelled, "cancelling parent Python task should succeed");

    let after_tasks = runtime.list_tasks();
    for rec in &after_tasks {
        assert!(
            matches!(rec.state, DurableAsyncTaskState::Cancelled { .. }),
            "task {} should be Cancelled after parent cascade, got {:?}",
            rec.task_id,
            rec.state
        );
    }

    let drained = inbox.drain_messages(OWNER_RUN_ID, "test_consumer", 1_700_000_050_000);
    let cancelled_msgs = drained
        .iter()
        .filter(|m| {
            matches!(
                m,
                AgentInboxMessage::AsyncToolCompleted {
                    is_error: true,
                    output_text,
                    ..
                } if output_text.contains("cancelled") || output_text.contains("ExplicitCancel")
            )
        })
        .count();
    assert_eq!(
        cancelled_msgs, 3,
        "expected 3 terminal Cancelled messages (parent + 2 child subagents) delivered to inbox"
    );
}

#[tokio::test]
async fn test_background_service_python_spawn_subagent_enforces_ram_budget_routing() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox);

    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);

    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed)
        .with_async_runtime(runtime.clone(), OWNER_RUN_ID);
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(spawn_tool)
        .expect("register spawn_subagent");

    let mut bg_py_tool = PythonTool::new()
        .with_async_runtime(runtime, OWNER_RUN_ID)
        .with_ram_budget_class("background_service");
    bg_py_tool.sync_from_registry(&registry);

    // 1. Attempting to spawn a heavy 4GB local model in BackgroundService fails with BackgroundRamAllowanceExceeded.
    let heavy_res = bg_py_tool
        .execute(&serde_json::json!({
            "code": "tools.spawn_subagent(prompt='heavy local task', model_tier='local_4gb')"
        }))
        .await;
    assert!(
        heavy_res.is_err(),
        "4GB local model in BackgroundService must fail fast with BackgroundRamAllowanceExceeded"
    );
    let err_str = heavy_res.unwrap_err().to_string();
    assert!(
        err_str.contains("BackgroundRamAllowanceExceeded"),
        "expected BackgroundRamAllowanceExceeded error, got: {err_str}"
    );

    // 2. Spawning with default or compact/remote tier routes cleanly under BackgroundService.
    let remote_ok = bg_py_tool
        .execute(&serde_json::json!({
            "code": "res = tools.spawn_subagent(prompt='light background task', model_tier='flm-mini')\nprint(res['model_tier'])"
        }))
        .await
        .expect("remote routed subagent should succeed");
    let stdout = remote_ok
        .get("stdout")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    assert!(
        stdout.contains("remote:flm-mini"),
        "expected automatic RemoteBackend routing in BackgroundService, got: {stdout}"
    );
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive verification of Python (`monty`) tool integration optimality:
//! 1. Dynamic Tool Registration Auto-Sync (late-registered tools automatically bridged to Python)
//! 2. Async Coroutine VM Suspension & Resumption across complex nested structures (lists, dicts, primitives)
//! 3. Name-Rewrite Safety (longest-first prefix preservation, string literals, and comment immutability)
//! 4. Network Taint Propagation, Replayed Provenance, and Quarantine Framing
//! 5. Parent-Child Task Lifecycle, Deferred Script Completion, and Cascaded Cancellation Cleanup
//! 6. Synchronous Inline Subagent Awaiting (`wait: true`)
#![cfg(test)]

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    AgentInbox, AsyncToolRuntime, BackendCaps, DurableOrchestrator, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, ManageTasksTool, NextEventFuture,
    ParsedToolCall, Permission, Policy, PythonTool, SpawnSubagentTool, TimerWheelService,
    TokenCount, TokenEvent, Tool, ToolCallId, ToolRegistry,
    durable::{AsyncTaskKind, DurableAsyncTaskState},
    execute_single_hardened,
    policy::Decision,
    provenance::Provenance,
    tool::{FunctionTool, ToolSpec},
    types::ToolName,
};
use serde_json::{Value, json};

const OWNER_RUN_ID: &str = "run_py_opt_test";
const TEST_TIMESTAMP_MS: u64 = 1_700_000_100_000;
const SUBAGENT_MOCK_DELAY: Duration = Duration::from_secs(15);
const TEST_ASYNC_UPGRADE_THRESHOLD_MS: u64 = 60_000;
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
async fn test_dynamic_tool_registration_auto_sync() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let py_tool = PythonTool::new();
    registry.register(py_tool).expect("register python");

    // Initially, a custom tool does NOT exist in registry or Python bridge.
    let code_before = r#"
try:
    tools.dynamic_sum(a=1, b=2)
    succeeded = True
except Exception as e:
    succeeded = False
{"succeeded": succeeded}
"#;
    let out_before = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({ "code": code_before }),
            None,
        )
        .await
        .expect("python executed");
    assert_eq!(out_before["result"]["succeeded"], json!(false));

    // Register dynamic_sum into registry AFTER Python tool is already registered.
    // Auto-sync must bridge it to Python without manual `sync_python_tool` calls.
    let dynamic_sum = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("dynamic_sum"),
            "Computes sum of two numbers",
            json!({
                "type": "object",
                "properties": {
                    "a": { "type": "number" },
                    "b": { "type": "number" }
                },
                "required": ["a", "b"]
            }),
        ),
        Permission::Pure,
        |args: &Value| {
            let a = args.get("a").and_then(Value::as_f64).unwrap_or(0.0);
            let b = args.get("b").and_then(Value::as_f64).unwrap_or(0.0);
            Ok(json!({ "sum": a + b }))
        },
    );
    registry
        .register_or_replace(Arc::new(dynamic_sum))
        .expect("register dynamic_sum");

    // Dispatch Python script again; dynamic_sum must now be seamlessly callable.
    let code_after = r#"
res = tools.dynamic_sum(a=19, b=23)
{"sum": res["sum"]}
"#;
    let out_after = registry
        .dispatch(
            &ToolName::new("python"),
            &json!({ "code": code_after }),
            None,
        )
        .await
        .expect("python executed after dynamic registration");
    assert_eq!(out_after["result"]["sum"], json!(42.0));
    assert_eq!(out_after["tool_calls_count"], json!(1));
}

#[tokio::test]
async fn test_async_coroutine_suspension_and_complex_data_marshaling() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let py_tool = PythonTool::new();
    registry.register(py_tool).expect("register python");

    // Register a tool that returns deeply nested structures containing lists, maps, nulls, floats, ints, bools.
    let complex_tool = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("fetch_complex_records"),
            "Fetches complex nested record structure",
            json!({
                "type": "object",
                "properties": {
                    "filter_prefix": { "type": "string" }
                }
            }),
        ),
        Permission::Pure,
        |args: &Value| {
            let prefix = args
                .get("filter_prefix")
                .and_then(Value::as_str)
                .unwrap_or("test");
            Ok(json!({
                "meta": {
                    "count": 3,
                    "active": true,
                    "score": 98.5,
                    "nullable": null
                },
                "items": [
                    { "id": 101, "label": format!("{prefix}_alpha"), "tags": ["rust", "python"] },
                    { "id": 102, "label": format!("{prefix}_beta"), "tags": ["async", "coroutine"] },
                    { "id": 103, "label": format!("{prefix}_gamma"), "tags": ["monty"] }
                ]
            }))
        },
    );
    registry
        .register_or_replace(Arc::new(complex_tool))
        .expect("register complex_tool");

    let code = r#"
data = tools.fetch_complex_records(filter_prefix="ferrisLM")
meta = data["meta"]
items = data["items"]

total_id = 0
all_tags = []
for item in items:
    total_id += item["id"]
    for t in item["tags"]:
        all_tags.append(t)

{
    "total_id": total_id,
    "tag_count": len(all_tags),
    "score": meta["score"],
    "is_active": meta["active"],
    "null_check": meta["nullable"] is None
}
"#;

    let out = registry
        .dispatch(&ToolName::new("python"), &json!({ "code": code }), None)
        .await
        .expect("dispatch complex data processing script");

    let res = &out["result"];
    assert_eq!(res["total_id"], json!(306));
    assert_eq!(res["tag_count"], json!(5));
    assert_eq!(res["score"], json!(98.5));
    assert_eq!(res["is_active"], json!(true));
    assert_eq!(res["null_check"], json!(true));
}

#[tokio::test]
async fn test_name_rewrite_safety_and_literal_comment_immutability() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let py_tool = PythonTool::new();
    registry.register(py_tool).expect("register python");

    // Register two tools where one name is an exact prefix of another:
    // `audit_log` vs `audit_log_extended`
    let tool_base = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("audit_log"),
            "Base audit log tool",
            json!({
                "type": "object",
                "properties": { "msg": { "type": "string" } }
            }),
        ),
        Permission::Pure,
        |args: &Value| {
            let msg = args.get("msg").and_then(Value::as_str).unwrap_or("");
            Ok(json!({ "echo": format!("base:{msg}") }))
        },
    );
    let tool_ext = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("audit_log_extended"),
            "Extended audit log tool",
            json!({
                "type": "object",
                "properties": { "msg": { "type": "string" } }
            }),
        ),
        Permission::Pure,
        |args: &Value| {
            let msg = args.get("msg").and_then(Value::as_str).unwrap_or("");
            Ok(json!({ "echo": format!("ext:{msg}") }))
        },
    );

    registry
        .register_or_replace(Arc::new(tool_base))
        .expect("register audit_log");
    registry
        .register_or_replace(Arc::new(tool_ext))
        .expect("register audit_log_extended");

    let code = r#"
# Comment test: tools.audit_log must not trigger premature substitution here
literal_string = "literal with tools.audit_log and tools.audit_log_extended untouched"
r1 = tools.audit_log_extended(msg="extended_call")
r2 = tools.audit_log(msg="base_call")

{
    "r1": r1["echo"],
    "r2": r2["echo"],
    "literal": literal_string
}
"#;

    let out = registry
        .dispatch(&ToolName::new("python"), &json!({ "code": code }), None)
        .await
        .expect("dispatch prefix-overlap script");

    let res = &out["result"];
    assert_eq!(res["r1"], json!("ext:extended_call"));
    assert_eq!(res["r2"], json!("base:base_call"));
    assert_eq!(
        res["literal"],
        json!("literal with tools.audit_log and tools.audit_log_extended untouched")
    );
    assert_eq!(out["tool_calls_count"], json!(2));
}

#[tokio::test]
async fn test_intra_script_network_taint_and_provenance_replay_quarantine() {
    let mut policy = Policy::default_desktop();
    policy.auto_approve.insert(Permission::Network);
    let mut registry = ToolRegistry::new(policy);
    let mut config = flm_config::FlmConfig::default();
    config.agent.async_upgrade_threshold_ms = TEST_ASYNC_UPGRADE_THRESHOLD_MS;
    registry.apply_flm_config(&config);
    let py_tool = PythonTool::new();
    registry.register(py_tool).expect("register python");

    let net_tool = FunctionTool::new(
        ToolSpec::new(
            ToolName::new("mock_remote_api"),
            "Fetches remote payload",
            json!({
                "type": "object",
                "properties": { "endpoint": { "type": "string" } }
            }),
        ),
        Permission::Network,
        |args: &Value| {
            let ep = args.get("endpoint").and_then(Value::as_str).unwrap_or("");
            Ok(json!({ "data": format!("remote_content_from_{ep}") }))
        },
    );
    registry
        .register_or_replace(Arc::new(net_tool))
        .expect("register mock_remote_api");

    let code = r#"
payload = tools.mock_remote_api(endpoint="https://api.example.com/v1")
print("fetched remote data:", payload["data"])
{"status": "ok", "fetched": payload["data"]}
"#;

    let args_val = json!({ "code": code });
    let args_raw = serde_json::to_string(&args_val).expect("serialize args");
    let call = ParsedToolCall {
        id: ToolCallId::new("call_py_taint_1"),
        index: 0,
        name: "python".to_owned(),
        arguments_raw: args_raw,
        arguments: args_val,
        was_repaired: false,
    };

    let hardened = execute_single_hardened(&registry, &call, Decision::Approve, None).await;
    assert!(
        !hardened.is_error,
        "execution failed: is_error={}, output={}",
        hardened.is_error, hardened.output
    );
    assert!(
        matches!(hardened.provenance, Provenance::Network { .. }),
        "provenance must be escalated to Network via PythonTool::replayed_provenance, got: {:?}",
        hardened.provenance
    );
    assert!(
        hardened.output.contains("<untrusted_tool_output>")
            && hardened.output.contains("</untrusted_tool_output>"),
        "network-tainted python output must be wrapped in quarantine framing: {}",
        hardened.output
    );
}

#[tokio::test]
async fn test_parent_script_completion_when_child_subagent_cancelled() {
    let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(Arc::clone(&orchestrator));
    let runtime = AsyncToolRuntime::new(inbox);
    let wheel = TimerWheelService::new(runtime.inbox().clone());

    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);

    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed)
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

    let code = r#"
sub = tools.spawn_subagent(prompt="Compute background analysis", role="analyzer", model_tier="compact")
print("spawned_sub=" + str(sub["task_id"]))
sub["task_id"]
"#;

    let out = py_tool
        .execute(&json!({ "code": code }))
        .await
        .expect("python script executes and spawns subagent");

    let stdout = out
        .get("stdout")
        .and_then(Value::as_str)
        .expect("stdout text");
    assert!(stdout.contains("spawned_sub="));

    let tasks_before = runtime.list_tasks();
    assert_eq!(
        tasks_before.len(),
        2,
        "1 parent Python task + 1 child Subagent task"
    );

    let parent_task = tasks_before
        .iter()
        .find(|t| matches!(t.kind, AsyncTaskKind::ToolCall { .. }))
        .expect("parent task record");
    let child_task = tasks_before
        .iter()
        .find(|t| matches!(t.kind, AsyncTaskKind::Subagent { .. }))
        .expect("child task record");

    let parent_tid = parent_task.task_id;
    let child_tid = child_task.task_id;

    // The child task is Running, so parent task status is deferred-running.
    assert!(matches!(parent_task.state, DurableAsyncTaskState::Running));
    assert!(matches!(child_task.state, DurableAsyncTaskState::Running));

    // Cancel ONLY the child subagent task.
    let cancelled = runtime.cancel_task(child_tid.as_str(), TEST_TIMESTAMP_MS);
    assert!(cancelled, "cancelling child subagent should succeed");

    // After the last child is cancelled, verify the deferred parent Python task
    // is automatically transitioned to Completed rather than leaking as Running!
    let tasks_after = runtime.list_tasks();
    let parent_after = tasks_after
        .iter()
        .find(|t| t.task_id == parent_tid)
        .expect("parent task record after cancellation");
    assert!(
        matches!(parent_after.state, DurableAsyncTaskState::Completed { .. }),
        "parent task must be transitioned to Completed once child completes/cancels, got: {:?}",
        parent_after.state
    );
}

#[tokio::test]
async fn test_subagent_spawn_wait_mode_inline_from_python() {
    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);

    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed);
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    registry
        .register(spawn_tool)
        .expect("register spawn_subagent");

    let py_tool = PythonTool::new();
    registry.register(py_tool).expect("register python");

    // Invoking spawn_subagent with `wait=True` returns immediately when timeout expires (or when completed).
    let code = r#"
res = tools.spawn_subagent(
    prompt="Immediate inline subagent execution",
    role="evaluator",
    model_tier="compact",
    wait=True,
    timeout_ms=50
)
{
    "has_status": "status" in res,
    "has_task_id": "task_id" in res,
    "role": res["role"]
}
"#;

    let out = registry
        .dispatch(&ToolName::new("python"), &json!({ "code": code }), None)
        .await
        .expect("dispatch python script with wait=True");

    let res = &out["result"];
    assert_eq!(res["has_status"], json!(true));
    assert_eq!(res["has_task_id"], json!(true));
    assert_eq!(res["role"], json!("evaluator"));
}

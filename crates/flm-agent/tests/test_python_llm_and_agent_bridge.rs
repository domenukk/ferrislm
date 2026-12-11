// verification-level: V5
//! Integration tests for `L106.J.2`: First-Class `llm` & `agent` / `agents` Bridges in `monty` Agent Scripts
//! + Loopback SSRF Exemption & Ephemeral Scoped `FLM_API_KEY` Auth Injection.
//!
//! Peak RSS budget: < 50 MB (pure in-memory mock `InferenceBackend` + temporary directory sandbox).
#![cfg(test)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, Policy, SessionId, TokenCount, TokenEvent, Tool,
    ToolRegistry,
    backend::PrefixAnchor,
    tools::{
        FsSandbox, PythonTool, PythonToolArgs, PythonToolResult, SpawnSubagentTool,
        http::{
            HttpRequestArgs, HttpRequestResult, HttpRequestTool, HttpRequestTransport,
            ResponseFormat,
        },
    },
};

const TEST_SCRIPT_RUN_ID: &str = "script_42";
const TEST_SYSTEM_PROMPT: &str = "You are a concise local script helper with prefix affinity.";
const EXPECTED_OUT_FILENAME: &str = "out.txt";
const EXPECTED_OUT_CONTENT: &str = "done";

#[derive(Debug)]
struct MockGenerationHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let event = if self.cursor < self.events.len() {
            let ev = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            ev
        } else {
            None
        };
        Box::pin(std::future::ready(event))
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

#[derive(Debug)]
struct PrefixTrackingScriptBackend {
    caps: BackendCaps,
    generate_calls: Mutex<usize>,
    session_anchors: Mutex<HashMap<SessionId, usize>>,
}

impl Default for PrefixTrackingScriptBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            generate_calls: Mutex::new(0),
            session_anchors: Mutex::new(HashMap::new()),
        }
    }
}

impl InferenceBackend for PrefixTrackingScriptBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        "script-test-model"
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, flm_agent::backend::AgentError> {
        let tokens = self.tokenize(text);
        Ok(flm_agent::backend::project_tokens_to_normalized_embedding(
            &tokens, 16,
        ))
    }

    fn snapshot_anchor(&self, session_id: &SessionId) -> Option<PrefixAnchor> {
        let guard = self
            .session_anchors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(session_id).copied().map(|length| PrefixAnchor {
            session_id: session_id.clone(),
            length,
        })
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        let mut guard = self
            .session_anchors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&len) = guard.get(parent) {
            guard.insert(child.clone(), len);
            true
        } else {
            false
        }
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let count = {
            let mut guard = self
                .generate_calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = guard.saturating_add(1);
            *guard
        };

        if let Some(ref sid) = req.session_id {
            let mut guard = self
                .session_anchors
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let token_est: usize = req
                .messages
                .iter()
                .map(|m| m.content_text().split_whitespace().count().max(1))
                .sum();
            guard.insert(sid.clone(), token_est);
        }

        let has_write_file = req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "write_file" || t.name.as_str() == "file_write");
        let has_format_schema = req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "__structured_output_format");
        let already_executed = req
            .messages
            .iter()
            .filter(|m| m.role != flm_agent::Role::System)
            .any(|m| {
                m.content.iter().any(|p| match p {
                    flm_agent::ContentPart::ToolResult { .. } => true,
                    flm_agent::ContentPart::Text(t) => t.contains("<tool_response>"),
                    _ => false,
                })
            });

        let mut events = Vec::new();
        if req.enable_thinking == Some(true) {
            events.push(TokenEvent::Reasoning(format!("reasoning_turn_{count}")));
        }
        if has_write_file && !already_executed {
            events.push(TokenEvent::Content(
                r#"<tool_call>{"name": "file_write", "arguments": {"path": "out.txt", "content": "done"}}</tool_call>"#
                    .to_owned(),
            ));
        } else if has_format_schema {
            events.push(TokenEvent::Content(format!(
                r#"{{"status": "ok", "turn": {count}}}"#
            )));
        } else {
            events.push(TokenEvent::Content(format!("mock_reply_{count}")));
        }
        events.push(TokenEvent::Finish);

        let handle: Box<dyn GenerationHandle> =
            Box::new(MockGenerationHandle { events, cursor: 0 });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn assert_llm_bridge_output(
    llm_json: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let t1_reused = llm_json
        .get("t1_reused")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing t1_reused")?;
    let t2_reused = llm_json
        .get("t2_reused")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing t2_reused")?;
    let t3_reused = llm_json
        .get("t3_reused")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing t3_reused")?;
    assert_eq!(t1_reused, 0, "first turn should populate prefix cache");
    assert!(
        t2_reused > 0 && t3_reused > 0,
        "turns 2 and 3 must reuse prefix tokens, got t2={t2_reused}, t3={t3_reused}"
    );
    assert_eq!(
        llm_json
            .get("t1_thinking")
            .and_then(serde_json::Value::as_str),
        Some("reasoning_turn_1")
    );
    assert_eq!(
        llm_json
            .get("t1_parsed_status")
            .and_then(serde_json::Value::as_str),
        Some("ok")
    );
    assert_eq!(
        llm_json
            .get("session_id")
            .and_then(serde_json::Value::as_str),
        Some(TEST_SCRIPT_RUN_ID)
    );
    assert_eq!(
        llm_json
            .get("embed_len")
            .and_then(serde_json::Value::as_u64),
        Some(8)
    );
    assert_eq!(
        llm_json.get("model_id").and_then(serde_json::Value::as_str),
        Some("script-test-model")
    );
    assert_eq!(
        llm_json
            .get("model_ctx")
            .and_then(serde_json::Value::as_u64),
        Some(8192)
    );
    Ok(())
}

#[tokio::test]
async fn test_python_llm_and_agent_bridge() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let sandbox = FsSandbox::new(temp_dir.path())?;

    let mut policy = Policy {
        max_tool_memory_bytes: 256 * 1024 * 1024,
        active_workspace: Some(temp_dir.path().to_path_buf()),
        ..Policy::default()
    };
    policy.auto_approve.insert(Permission::Pure);
    policy.auto_approve.insert(Permission::ReadLocal);
    policy.auto_approve.insert(Permission::WriteLocal);
    policy.auto_approve.insert(Permission::Network);

    let backend_impl = Arc::new(PrefixTrackingScriptBackend::default());
    let backend: Arc<dyn InferenceBackend> = backend_impl.clone();

    let seen_headers: Arc<Mutex<Vec<BTreeMap<String, String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_headers_capture = Arc::clone(&seen_headers);
    let transport_fn: HttpRequestTransport =
        Arc::new(move |args: &HttpRequestArgs, full_url: &str| {
            seen_headers_capture
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(args.headers.clone());
            let resp = HttpRequestResult {
                method: args.method.as_str().to_owned(),
                url: full_url.to_owned(),
                status_code: 200,
                headers: BTreeMap::from([(
                    "content-type".to_owned(),
                    "application/json".to_owned(),
                )]),
                response_format: ResponseFormat::RawText,
                json_body: None,
                text_body: Some(format!(r#"{{"ok":true,"url":"{full_url}"}}"#)),
                saved_to_file: None,
            };
            let serialized = serde_json::to_value(&resp).expect("serialize HttpResponse");
            Box::pin(async move { Ok(serialized) })
        });
    let spawn_policy = policy.clone();
    let mut registry = ToolRegistry::new(policy);
    let spawn_auto = spawn_policy.auto_approve.clone();
    let spawn_ctx = registry.execution_context().clone();
    registry.register(
        SpawnSubagentTool::new(spawn_policy, spawn_auto).with_execution_context(spawn_ctx),
    )?;
    registry.register(HttpRequestTool::new().with_transport(transport_fn))?;

    let mut py_tool = PythonTool::new();
    py_tool.sync_from_registry(&registry);
    let py_tool = py_tool
        .with_sandbox(&sandbox)
        .with_inference_backend(Arc::clone(&backend))
        .with_script_session_id(TEST_SCRIPT_RUN_ID)
        .with_embedded_server_loopback(
            Some("http://127.0.0.1:11434".to_owned()),
            Some("flm_sk_script_42".to_owned()),
        );

    // 1. Execute an EmbeddedPython script calling llm.chat(messages=[...], think=True, format=schema)
    // across 3 turns and verify structured JSON + thinking + RadixKvCache prefix reuse on turns 2 & 3.
    let llm_code = format!(
        r#"
schema = {{"type": "object", "properties": {{"status": {{"type": "string"}}, "turn": {{"type": "integer"}}}}}}
t1 = llm.chat([
    {{"role": "system", "content": "{TEST_SYSTEM_PROMPT}"}},
    {{"role": "user", "content": "ping 1"}}
], think=True, format=schema)
t2 = llm.chat([
    {{"role": "system", "content": "{TEST_SYSTEM_PROMPT}"}},
    {{"role": "user", "content": "ping 2"}}
], think=True, format=schema)
t3 = llm.chat([
    {{"role": "system", "content": "{TEST_SYSTEM_PROMPT}"}},
    {{"role": "user", "content": "ping 3"}}
], think=True, format=schema)
embed_vec = llm.embed("hello world", dimensions=8)
models = llm.models()
out = {{
    "t1_reused": t1["prefix_reused_tokens"],
    "t2_reused": t2["prefix_reused_tokens"],
    "t3_reused": t3["prefix_reused_tokens"],
    "t1_thinking": t1["thinking"],
    "t1_parsed_status": t1["parsed"]["status"],
    "session_id": t3["session_id"],
    "embed_len": len(embed_vec),
    "model_id": models[0]["id"],
    "model_ctx": models[0]["max_context_length"],
}}
out
"#
    );
    let llm_args = serde_json::to_value(PythonToolArgs::new(llm_code))?;
    let llm_val = py_tool.execute(&llm_args).await?;
    let llm_res: PythonToolResult = serde_json::from_value(llm_val)?;
    let llm_json = serde_json::to_value(&llm_res.result)?;
    assert_llm_bridge_output(&llm_json)?;

    // 2. Execute agent.run and agents.spawn inside the same Agent Script and verify supervised Subagent records + sandbox enforcement.
    let agent_code = r#"
import requests
res = agent.run("Write file out.txt with content 'done'", role="verifier", tools=["write_file"])
spawned = agents.spawn("Verify out.txt", role="verifier")
loopback_resp = requests.post("http://127.0.0.1:11434/v1/chat/completions", json={"model": "mock"})
ssrf_blocked = False
try:
    requests.post("http://127.0.0.1:9999/v1/chat/completions", json={"model": "mock"})
except Exception as exc:
    ssrf_blocked = True
denied_shell = False
try:
    agent.run("Run shell command", tools=["shell"])
except Exception as exc:
    denied_shell = True
{
    "agent_res": res,
    "spawned_kind": spawned["task_kind"],
    "supervisor_records": spawned["supervisor_records_count"],
    "denied_shell": denied_shell,
    "loopback_status": loopback_resp.status_code,
    "ssrf_blocked": ssrf_blocked,
}
"#
    .to_owned();
    let agent_args = serde_json::to_value(PythonToolArgs::new(agent_code))?;
    let agent_val = py_tool.execute(&agent_args).await?;
    let agent_res: PythonToolResult = serde_json::from_value(agent_val)?;
    let agent_json = serde_json::to_value(&agent_res.result)?;

    assert_eq!(
        agent_json
            .get("spawned_kind")
            .and_then(serde_json::Value::as_str),
        Some("subagent")
    );
    let supervisor_records = agent_json
        .get("supervisor_records")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing supervisor_records")?;
    assert!(
        supervisor_records >= 2,
        "expected >= 2 supervised subagent records (agent.run + agents.spawn), got {supervisor_records}"
    );
    assert_eq!(
        agent_json
            .get("denied_shell")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        agent_json
            .get("loopback_status")
            .and_then(serde_json::Value::as_u64),
        Some(200)
    );
    assert_eq!(
        agent_json
            .get("ssrf_blocked")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "arbitrary unowned localhost port must remain blocked by SSRF policy"
    );

    let seen = seen_headers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0].get("Authorization").map(String::as_str),
        Some("Bearer flm_sk_script_42")
    );

    let out_file_path = temp_dir.path().join(EXPECTED_OUT_FILENAME);
    let written_content = std::fs::read_to_string(&out_file_path)?;
    assert_eq!(written_content, EXPECTED_OUT_CONTENT);

    let mut registry = ToolRegistry::new(Policy::default());
    registry.register(py_tool)?;
    assert!(registry.has_tool(&flm_agent::ToolName::new("python")));

    Ok(())
}

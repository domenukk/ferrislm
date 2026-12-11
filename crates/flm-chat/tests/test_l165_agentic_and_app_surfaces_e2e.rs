// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration verification for `L165.D.1`:
//! 1. `spawn_subagent` tool calls, `@<role>` handle addressing, `send_message`, `list_agents`,
//!    `report_to_parent`, and `SubagentSupervisor` prefix-fork execution;
//! 2. `monty` in-process Python script execution (`PythonTool`) with persistent `PythonSessionStore`
//!    variables across turns;
//! 3. Spawning subagents (`spawn_agent(prompt, role=..., tools=...)`) and invoking LLM queries
//!    (`llm_query(...)`, `llm_batch(...)`) directly from inside Python scripts via `PythonLlmBridge`;
//! 4. Skills (`read_skill`), workspace file/shell tools, slash commands, and live event emission
//!    (`ChatEvent::ThinkingDelta` from `TokenEvent::Reasoning`, `ChatEvent::ToolCall`,
//!    `ChatEvent::ToolResult`, and `ChatEvent::SubagentCompleted`).
#![cfg(test)]

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use flm_agent::{
    AgentInboxMessage, AsyncExecutionContext, BackendCaps, ConversationId as AgentConversationId,
    ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend,
    NextEventFuture, Permission, Policy, PythonTool, ReportToParentArgs, SessionId,
    SpawnSubagentTool, SubagentOutcomeStatus, TokenCount, TokenEvent, Tool, ToolName, ToolRegistry,
    backend::PrefixAnchor,
    durable::AsyncTaskId,
    mailbox::{AgentDirectoryEntry, ListAgentsTool, SendAgentMessageTool},
    tools::{FsSandbox, PythonToolResult, python::PythonSessionStore},
};
use flm_chat::{ChatApp, ChatConfig, ChatEvent, PresetId, UserInput};
use serde_json::json;

const PARENT_RUN_ID: &str = "run_l165_d1_parent";
const PARENT_MODEL_ID: &str = "flm-tiny-local";
const SCRIPT_SESSION_ID: &str = "script_l165_d1";

#[derive(Debug)]
struct ScriptedHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if self.cursor < self.events.len() {
            let item = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            item
        } else {
            None
        };
        Box::pin(std::future::ready(ev))
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

#[derive(Debug)]
struct AgenticE2eBackend {
    caps: BackendCaps,
    calls: Mutex<usize>,
    session_anchors: Mutex<HashMap<SessionId, usize>>,
    forked_pairs: Mutex<Vec<(SessionId, SessionId)>>,
}

impl Default for AgenticE2eBackend {
    fn default() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16384),
                execution_path: ExecutionPath::Mock,
            },
            calls: Mutex::new(0),
            session_anchors: Mutex::new(HashMap::new()),
            forked_pairs: Mutex::new(Vec::new()),
        }
    }
}

impl InferenceBackend for AgenticE2eBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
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
        self.forked_pairs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((parent.clone(), child.clone()));
        let mut guard = self
            .session_anchors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let parent_len = guard.get(parent).copied().unwrap_or(16);
        guard.insert(child.clone(), parent_len);
        true
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let call_idx = {
            let mut g = self
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *g = g.saturating_add(1);
            *g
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
            guard.insert(sid.clone(), token_est.max(8));
        }

        let has_write_file = req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "write_file" || t.name.as_str() == "file_write");
        let has_report_to_parent = req
            .tools
            .iter()
            .any(|t| t.name.as_str() == "report_to_parent");
        let already_wrote_file = req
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

        let last_user_text = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == flm_agent::Role::User)
            .map_or_else(String::new, flm_agent::Message::content_text);
        let has_chat_tool_trigger = req.messages.iter().any(|m| {
            m.role == flm_agent::Role::User && m.content_text().contains("TRIGGER_CHAT_TOOL_TURN")
        });

        let mut events = Vec::new();
        if req.enable_thinking == Some(true) {
            events.push(TokenEvent::Reasoning(format!("thought_step_{call_idx}")));
        }

        if has_chat_tool_trigger && !already_wrote_file {
            events.push(TokenEvent::Reasoning(
                "Inspecting workspace via file_write before answering.".to_owned(),
            ));
            events.push(TokenEvent::Content(
                r#"<tool_call>{"name": "file_write", "arguments": {"path": "chat_turn_note.txt", "content": "written_from_chat_turn"}}</tool_call>"#
                    .to_owned(),
            ));
        } else if has_write_file && !already_wrote_file {
            events.push(TokenEvent::Content(
                r#"<tool_call>{"name": "file_write", "arguments": {"path": "subagent_out.txt", "content": "subagent_payload_ok"}}</tool_call>"#
                    .to_owned(),
            ));
        } else if has_report_to_parent && already_wrote_file {
            events.push(TokenEvent::Content(
                r#"<tool_call>{"name": "report_to_parent", "arguments": {"status": "completed", "summary": "Subagent wrote subagent_out.txt", "key_findings": ["subagent_payload_ok"], "modified_files": ["subagent_out.txt"]}}</tool_call>"#
                    .to_owned(),
            ));
        } else {
            events.push(TokenEvent::Content(format!(
                "reply_{call_idx}:{}",
                last_user_text.lines().next().unwrap_or("ok")
            )));
        }
        events.push(TokenEvent::Finish);

        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle { events, cursor: 0 });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

async fn verify_subagent_handles_and_mailbox(
    ctx: &AsyncExecutionContext,
    backend: &Arc<dyn InferenceBackend>,
    parent_policy: &Policy,
) -> Result<(SpawnSubagentTool, String), Box<dyn std::error::Error>> {
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());
    ctx.subagent_supervisor.set_backend(Arc::clone(backend));
    ctx.subagent_supervisor
        .set_parent_session_id(PARENT_RUN_ID, SessionId::new(SCRIPT_SESSION_ID));
    let _parent_anchor = backend
        .generate(GenerateRequest {
            messages: vec![flm_agent::Message::user("seed parent prefix cache")],
            temperature: 0.0,
            top_p: 1.0,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: Some(TokenCount::new(4)),
            session_id: Some(SessionId::new(SCRIPT_SESSION_ID)),
            priority: flm_config::RunPriority::Interactive,
            mode: flm_config::SessionExecutionMode::Standard,
            enable_thinking: Some(false),
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: Vec::new(),
            tool_choice: None,
            grammar_schema: None,
        })
        .await?;

    let registered_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID,
        "@orchestrator",
        "orchestrator",
        None,
        PARENT_MODEL_ID,
        "running",
        1_700_000_000_000,
    ));
    assert_eq!(registered_handle, "@orchestrator");

    let allowed_perms = HashSet::from([
        Permission::Pure,
        Permission::ReadLocal,
        Permission::WriteLocal,
    ]);
    let spawn_tool = SpawnSubagentTool::new(parent_policy.clone(), allowed_perms)
        .with_execution_context(ctx.clone())
        .with_async_runtime(ctx.runtime.clone(), PARENT_RUN_ID);

    let spawned_a = spawn_tool
        .execute(&json!({
            "prompt": "Audit crate boundaries",
            "role": "Code Reviewer",
            "wait_for_completion": false
        }))
        .await?;
    assert_eq!(spawned_a["status"], json!("spawned"));
    assert_eq!(spawned_a["role_handle"], json!("@code-reviewer"));
    let child_id = spawned_a["subagent_id"]
        .as_str()
        .ok_or("missing subagent_id")?
        .to_owned();

    let send_tool = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(PARENT_RUN_ID);
    let send_res = send_tool.execute_sync(&json!({
        "to": "@code-reviewer",
        "message": "Focus on crates/flm-agent/src/tools"
    }))?;
    assert_eq!(send_res["delivered"], json!(true));
    assert_eq!(send_res["resolved_agent_id"], json!(child_id));

    let list_tool = ListAgentsTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_parent_id(PARENT_RUN_ID);
    let listed_active = list_tool.execute_sync(&json!({ "include_completed": false }))?;
    let active_arr = listed_active["agents"]
        .as_array()
        .ok_or("agents must be array")?;
    assert!(
        active_arr.iter().any(|a| {
            a["agent_id"] == json!(child_id)
                && a["handle"] == json!("@code-reviewer")
                && a["unread_inbox_count"] == json!(1)
        }),
        "list_agents must report @code-reviewer with unread_inbox_count=1: {listed_active}"
    );

    let completed_ev = ctx.subagent_supervisor.record_report_to_parent(
        &child_id,
        ReportToParentArgs {
            status: SubagentOutcomeStatus::Completed,
            summary: "Completed boundary audit".to_owned(),
            key_findings: vec!["All tool boundaries clean".to_owned()],
            modified_files: Vec::new(),
            artifacts: Vec::new(),
        },
    )?;
    assert_eq!(completed_ev.status, SubagentOutcomeStatus::Completed);
    assert_eq!(completed_ev.subagent_id, child_id);
    Ok((spawn_tool, child_id))
}

async fn verify_python_session_and_llm_bridge(
    ws_dir: &std::path::Path,
    ctx: &AsyncExecutionContext,
    parent_policy: &Policy,
    spawn_tool: SpawnSubagentTool,
    backend_impl: &Arc<AgenticE2eBackend>,
    backend: &Arc<dyn InferenceBackend>,
) -> Result<(), Box<dyn std::error::Error>> {
    let sandbox = FsSandbox::new(ws_dir)?;
    let session_store = PythonSessionStore::new();
    let mut registry = ToolRegistry::new(parent_policy.clone());
    registry.set_execution_context(ctx.clone());
    registry.register(spawn_tool)?;

    let mut py_tool = PythonTool::new().with_session_store(session_store.clone());
    py_tool.sync_from_registry(&registry);
    let py_tool = py_tool
        .with_sandbox(&sandbox)
        .with_inference_backend(Arc::clone(backend))
        .with_script_session_id(SCRIPT_SESSION_ID);

    let py_turn1_code = r#"
persisted_counter = 41
persisted_tags = ["alpha", "beta"]
single_q = llm_query("Explain prefix reuse", think=True)
batch_q = llm_batch([
    "Batch question 1",
    {"prompt": "Batch question 2", "think": True},
])
{
    "single_text": single_q["text"],
    "single_thinking": single_q["thinking"],
    "batch_len": len(batch_q),
    "batch_0_idx": batch_q[0]["batch_index"],
    "batch_1_idx": batch_q[1]["batch_index"],
    "batch_1_reused": batch_q[1]["prefix_reused_tokens"],
}
"#;
    let py_turn1_raw = py_tool
        .execute(&json!({
            "code": py_turn1_code,
            "session": "repl_main",
        }))
        .await?;
    let py_turn1_res: PythonToolResult = serde_json::from_value(py_turn1_raw)?;
    let py_turn1_json = serde_json::to_value(&py_turn1_res.result)?;

    assert!(
        py_turn1_json["single_text"]
            .as_str()
            .unwrap_or("")
            .contains("Explain prefix reuse"),
        "llm_query must return generated text: {py_turn1_json}"
    );
    assert!(
        !py_turn1_json["single_thinking"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "llm_query(think=True) must capture reasoning tokens: {py_turn1_json}"
    );
    assert_eq!(py_turn1_json["batch_len"], json!(2));
    assert_eq!(py_turn1_json["batch_0_idx"], json!(0));
    assert_eq!(py_turn1_json["batch_1_idx"], json!(1));
    assert!(
        py_turn1_json["batch_1_reused"].as_u64().unwrap_or(0) > 0,
        "second item in llm_batch must reuse session prefix tokens: {py_turn1_json}"
    );

    let py_turn2_code = r#"
persisted_counter = persisted_counter + 1
persisted_tags.append("gamma")
sub = spawn_agent(
    "Write subagent_out.txt and report back",
    role="File Worker",
    tools=["write_file", "read_file"]
)
{
    "counter": persisted_counter,
    "tags": persisted_tags,
    "sub_kind": sub["task_kind"],
    "sub_handle": sub["role_handle"],
    "sub_session": sub["session_id"],
    "supervisor_count": sub["supervisor_records_count"],
}
"#;
    let py_turn2_raw = py_tool
        .execute(&json!({
            "code": py_turn2_code,
            "session": "repl_main",
        }))
        .await?;
    let py_turn2_res: PythonToolResult = serde_json::from_value(py_turn2_raw)?;
    let py_turn2_json = serde_json::to_value(&py_turn2_res.result)?;

    assert_eq!(py_turn2_json["counter"], json!(42));
    assert_eq!(py_turn2_json["tags"], json!(["alpha", "beta", "gamma"]));
    assert_eq!(py_turn2_json["sub_kind"], json!("subagent"));
    assert_eq!(py_turn2_json["sub_handle"], json!("@file-worker"));
    assert!(
        py_turn2_json["supervisor_count"].as_u64().unwrap_or(0) >= 2,
        "SubagentSupervisor must record both spawned subagents: {py_turn2_json}"
    );
    assert_eq!(
        std::fs::read_to_string(ws_dir.join("subagent_out.txt"))?,
        "subagent_payload_ok",
        "spawn_agent child subagent must execute file_write tool inside workspace sandbox"
    );
    let forked = backend_impl
        .forked_pairs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(
        !forked.is_empty(),
        "spawn_agent must fork parent session prefix into child subagent session"
    );

    let stored_globals = session_store
        .get_session_globals(None::<&AgentConversationId>, "repl_main")
        .ok_or("expected persisted globals in PythonSessionStore")?;
    assert!(stored_globals.contains_key("persisted_counter"));
    assert!(stored_globals.contains_key("persisted_tags"));
    Ok(())
}

async fn verify_chat_app_skills_slash_and_events(
    store_dir: &std::path::Path,
    ws_dir: &std::path::Path,
    backend: &Arc<dyn InferenceBackend>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut chat_cfg = ChatConfig::new(store_dir);
    chat_cfg.workdir = ws_dir.to_path_buf();
    chat_cfg.auto_title = false;
    chat_cfg.agent_config.policy.write_local = flm_config::Decision::Approve;
    let app = ChatApp::open(chat_cfg, Arc::clone(backend)).await?;
    app.set_model_status("edge0-8b", flm_chat::ModelStatus::Ready, None)
        .await;

    let app_tools = app.tools();
    let read_skill = app_tools
        .get(&ToolName::new("read_skill"))
        .ok_or("read_skill must be registered in ChatApp")?;
    let skill_out = read_skill.execute_sync(&json!({ "name": "code_review" }))?;
    assert_eq!(skill_out["name"], json!("code_review"));
    assert_eq!(skill_out["source"], json!("built-in"));

    let conv_id = app.create(PresetId::assistant()).await?;
    let slash_out = app
        .execute_slash_command(&conv_id, "/skills")
        .await?
        .to_display_markdown();
    assert!(
        slash_out.contains("code_review") && slash_out.contains("security_audit"),
        "/skills slash command must list built-in skills: {slash_out}"
    );

    let async_tid = AsyncTaskId::from_seq(77);
    let _msg_id = app.inner().execution_context.inbox.deliver(
        conv_id.as_str(),
        AgentInboxMessage::AsyncToolCompleted {
            task_id: async_tid,
            tool_name: "spawn_subagent".to_owned(),
            duration_ms: 15,
            is_error: false,
            output_text: "Subagent @code-reviewer completed boundary audit".to_owned(),
        },
        1_700_000_000_500,
    );

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("TRIGGER_CHAT_TOOL_TURN"))
        .await?;
    let mut saw_thinking_delta = false;
    let mut saw_tool_call = false;
    let mut saw_tool_result = false;
    let mut saw_drained_inbox_result = false;
    let mut saw_done = false;

    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ThinkingDelta { text, .. } | ChatEvent::Reasoning { text }
                if !text.is_empty() =>
            {
                saw_thinking_delta = true;
            }
            ChatEvent::ToolCall { name, .. } if name.as_str() == "file_write" => {
                saw_tool_call = true;
            }
            ChatEvent::ToolResult {
                id, ok, preview, ..
            } => {
                if id.as_str() == async_tid.as_str() && ok && preview.contains("@code-reviewer") {
                    saw_drained_inbox_result = true;
                } else if ok {
                    saw_tool_result = true;
                }
            }
            ChatEvent::Done { .. } => {
                saw_done = true;
                break;
            }
            ChatEvent::Error(err) => {
                return Err(format!("unexpected ChatEvent::Error: {err}").into());
            }
            _ => {}
        }
    }

    assert!(
        saw_thinking_delta,
        "turn stream must emit ChatEvent::ThinkingDelta / Reasoning from TokenEvent::Reasoning"
    );
    assert!(
        saw_tool_call,
        "turn stream must emit ChatEvent::ToolCall for file_write"
    );
    assert!(
        saw_tool_result,
        "turn stream must emit ChatEvent::ToolResult for file_write"
    );
    assert!(
        saw_drained_inbox_result,
        "turn stream must forward drained inbox completion as ChatEvent::ToolResult"
    );
    assert!(saw_done, "turn stream must complete with ChatEvent::Done");
    assert_eq!(
        std::fs::read_to_string(ws_dir.join("chat_turn_note.txt"))?,
        "written_from_chat_turn"
    );
    Ok(())
}

#[tokio::test]
async fn test_l165_d1_subagents_python_session_llm_bridge_and_app_surfaces_e2e()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let ws_dir = temp.path().join("workspace");
    let store_dir = temp.path().join("store");
    std::fs::create_dir_all(&ws_dir)?;
    std::fs::create_dir_all(&store_dir)?;

    let backend_impl = Arc::new(AgenticE2eBackend::default());
    let backend: Arc<dyn InferenceBackend> = backend_impl.clone();

    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID);
    let mut parent_policy = Policy::default_desktop();
    parent_policy.max_tool_memory_bytes = 256 * 1024 * 1024;
    parent_policy.active_workspace = Some(ws_dir.clone());
    parent_policy.auto_approve.insert(Permission::Pure);
    parent_policy.auto_approve.insert(Permission::ReadLocal);
    parent_policy.auto_approve.insert(Permission::WriteLocal);

    let (spawn_tool, _child_id) =
        verify_subagent_handles_and_mailbox(&ctx, &backend, &parent_policy).await?;
    verify_python_session_and_llm_bridge(
        &ws_dir,
        &ctx,
        &parent_policy,
        spawn_tool,
        &backend_impl,
        &backend,
    )
    .await?;
    Box::pin(verify_chat_app_skills_slash_and_events(
        &store_dir, &ws_dir, &backend,
    ))
    .await?;

    Ok(())
}

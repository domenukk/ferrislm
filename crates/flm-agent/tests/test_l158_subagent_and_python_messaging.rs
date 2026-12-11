// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end tests for inter-agent messaging across `@parent` / `parent` recipient resolution,
//! tool-set monotonicity on `set_execution_context`, disambiguated peer trajectory handles (`@slug-2`,
//! `@parent-2`), on-device subagent Zone-0 messaging tools, and Monty Python `agent.send_message`.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    AgentInboxMessage, AsyncExecutionContext, BackendCaps, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, NextEventFuture, Policy,
    SharedWorkspaceContext, SubagentOutcomeStatus, TOOL_NAME_LIST_AGENTS, TOOL_NAME_SEND_MESSAGE,
    TokenCount, TokenEvent, Tool, ToolError, ToolName, ToolRegistry, WorkspaceContext,
    mailbox::{IntrospectedTrajectoryRecord, ListAgentsTool, SendAgentMessageTool},
    subagent::SubagentSpawnRequest,
};
use serde_json::json;

const PARENT_RUN_ID_A: &str = "run_11111111-1111-1111-1111-111111111111";
const PARENT_RUN_ID_B: &str = "run_22222222-2222-2222-2222-222222222222";
const CHILD_MODEL_ID: &str = "local-worker-v1";
const TEST_SUBAGENT_MAX_STEPS: u32 = 4;
const TEST_START_MS: u64 = 1_700_000_000_000;

#[tokio::test]
async fn test_l158_child_to_parent_monotonic_rebind_and_peer_handle_disambiguation()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    let (_task_id, sub_id, _cancel, _prompt) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Shard Inspector".to_owned(),
            prompt: "Inspect shard layout".to_owned(),
            model_tier: CHILD_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );
    let sub_id_str = sub_id.to_string();

    // 1. Child calling send_message(to = "@parent") and send_message(to = "parent") resolves strictly to PARENT_RUN_ID_A.
    let child_send = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(&sub_id_str);
    for target in ["@parent", "parent"] {
        let res = child_send.execute_sync(&json!({
            "to": target,
            "content": format!("status update via {target}")
        }))?;
        assert_eq!(res["delivered"], json!(true));
        assert_eq!(res["resolved_agent_id"], json!(PARENT_RUN_ID_A));
    }
    let parent_msgs = ctx
        .inbox
        .drain_messages(PARENT_RUN_ID_A, "turn_parent_rx", TEST_START_MS);
    assert_eq!(parent_msgs.len(), 2);

    // 2. Parentless caller sending to "parent" or "@parent" fails closed with NotFound (zero cross-tenant leakage).
    let top_level_send = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(PARENT_RUN_ID_B);
    for target in ["@parent", "parent"] {
        let err = top_level_send.execute_sync(&json!({
            "to": target,
            "content": "must not leak to PARENT_RUN_ID_A"
        }));
        assert!(
            matches!(err, Err(ToolError::NotFound { .. })),
            "parentless caller sending to '{target}' must return NotFound, got {err:?}"
        );
    }

    // 3. Minimal registry with only send_message + list_agents preserves strict tool-set monotonicity (exact len == 2).
    let mut minimal_reg = ToolRegistry::new(Policy::default_desktop());
    minimal_reg.register_or_replace_llm_tool(SendAgentMessageTool::default())?;
    minimal_reg.register_or_replace_llm_tool(ListAgentsTool::default())?;
    let mut rebound_ctx = ctx.clone();
    rebound_ctx.run_id = sub_id_str.clone();
    minimal_reg.set_execution_context(rebound_ctx);
    assert_eq!(
        minimal_reg.tool_names().len(),
        2,
        "set_execution_context must strictly preserve existing tool count without injecting unrequested builtins: {:?}",
        minimal_reg.tool_names()
    );
    assert!(minimal_reg.get(&ToolName::new("terminal_exec")).is_none());
    assert!(minimal_reg.get(&ToolName::new("spawn_subagent")).is_none());
    let rebound_send = minimal_reg
        .get(&ToolName::new(TOOL_NAME_SEND_MESSAGE))
        .ok_or("missing rebound send_message")?;
    let rebound_res = rebound_send.execute_sync(&json!({
        "to": "@parent",
        "content": "rebound minimal registry message"
    }))?;
    assert_eq!(rebound_res["resolved_agent_id"], json!(PARENT_RUN_ID_A));
    assert_eq!(rebound_res["sender_id"], json!(sub_id_str));

    // 4. Disambiguated peer trajectory handles (@new-chat, @new-chat-2, and reserved @parent -> @parent-2)
    // round-trip identically between list_agents and send_message, and remove_trajectory purges deleted chats.
    for (tid, title) in [
        ("conv_peer_01", "New Chat"),
        ("conv_peer_02", "New Chat"),
        ("conv_peer_03", "Parent"),
    ] {
        ctx.mailbox_hub
            .register_trajectory(IntrospectedTrajectoryRecord {
                trajectory_id: tid.to_owned(),
                parent_trajectory_id: None,
                title: title.to_owned(),
                active_model_id: CHILD_MODEL_ID.to_owned(),
                models_used: vec![CHILD_MODEL_ID.to_owned()],
                turns: Vec::new(),
            });
    }
    let list_tool = minimal_reg
        .get(&ToolName::new(TOOL_NAME_LIST_AGENTS))
        .ok_or("missing rebound list_agents")?;
    let listed = list_tool.execute_sync(&json!({}))?;
    let agents = listed["agents"].as_array().ok_or("agents array")?;
    assert!(
        agents
            .iter()
            .any(|a| a["agent_id"] == json!("conv_peer_02") && a["handle"] == json!("@new-chat-2")),
        "expected @new-chat-2 for second 'New Chat' peer trajectory: {listed}"
    );
    assert!(
        agents
            .iter()
            .any(|a| a["agent_id"] == json!("conv_peer_03") && a["handle"] == json!("@parent-2")),
        "expected 'Parent' peer chat to disambiguate to @parent-2 so @parent stays reserved: {listed}"
    );

    let to_chat2 = rebound_send.execute_sync(&json!({
        "to": "@new-chat-2",
        "content": "hello second new chat"
    }))?;
    assert_eq!(to_chat2["resolved_agent_id"], json!("conv_peer_02"));
    assert_eq!(to_chat2["resolved_handle"], json!("@new-chat-2"));

    let to_parent_chat = rebound_send.execute_sync(&json!({
        "to": "@parent-2",
        "content": "hello peer chat titled Parent"
    }))?;
    assert_eq!(to_parent_chat["resolved_agent_id"], json!("conv_peer_03"));
    assert_eq!(to_parent_chat["resolved_handle"], json!("@parent-2"));

    assert!(ctx.mailbox_hub.remove_trajectory("conv_peer_02"));
    let listed_after_delete = list_tool.execute_sync(&json!({}))?;
    let agents_after = listed_after_delete["agents"]
        .as_array()
        .ok_or("agents array")?;
    assert!(
        !agents_after
            .iter()
            .any(|a| a["agent_id"] == json!("conv_peer_02")),
        "deleted peer trajectory must not linger in list_agents"
    );

    Ok(())
}

#[derive(Debug)]
struct LocalMessagingSubagentBackend {
    caps: BackendCaps,
    step: AtomicUsize,
}

impl LocalMessagingSubagentBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::CpuReference,
            },
            step: AtomicUsize::new(0),
        }
    }
}

#[derive(Debug)]
struct VecEventHandle(std::vec::IntoIter<TokenEvent>);

impl GenerationHandle for VecEventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.0.next() })
    }
    fn abort(&mut self) {}
}

impl InferenceBackend for LocalMessagingSubagentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        CHILD_MODEL_ID
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let user_blob: String = req
            .messages
            .iter()
            .map(|m| format!("{:?}", m.content))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            req.tools
                .iter()
                .any(|t| t.name.as_str() == TOOL_NAME_SEND_MESSAGE),
            "on-device subagent Zone-0 tools must retain send_message: {:?}",
            req.tools
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            req.tools
                .iter()
                .any(|t| t.name.as_str() == TOOL_NAME_LIST_AGENTS),
            "on-device subagent Zone-0 tools must retain list_agents"
        );
        let idx = self.step.fetch_add(1, Ordering::SeqCst);
        let content = if idx == 0 {
            "<tool_call>{\"name\":\"list_agents\",\"arguments\":{}}</tool_call>\n\
             <tool_call>{\"name\":\"send_message\",\"arguments\":{\"to\":\"@auditor\",\"content\":\"Sibling invariant verified\"}}</tool_call>\n\
             <tool_call>{\"name\":\"send_message\",\"arguments\":{\"to\":\"@parent\",\"content\":\"Parent progress ping\"}}</tool_call>"
                .to_owned()
        } else {
            assert!(
                user_blob.contains("@auditor"),
                "list_agents result must expose @auditor to sibling subagent"
            );
            "<tool_call>{\"name\":\"report_to_parent\",\"arguments\":{\"status\":\"completed\",\"summary\":\"Coordinated with @auditor and @parent\"}}</tool_call>".to_owned()
        };
        let events = vec![TokenEvent::Content(content), TokenEvent::Finish];
        Box::pin(async move {
            let h: Box<dyn GenerationHandle> = Box::new(VecEventHandle(events.into_iter()));
            Ok(h)
        })
    }
}

#[tokio::test]
async fn test_l158_live_local_subagent_sibling_and_parent_messaging_and_python_bridge()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let mut policy = Policy::default_desktop();
    policy.set_active_workspace(Some(tmp.path().to_path_buf()));
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    let mut parent_reg =
        ToolRegistry::with_builtins(policy.clone()).with_execution_context(ctx.clone());
    parent_reg.set_workspace_context(SharedWorkspaceContext::new(WorkspaceContext::new(
        tmp.path(),
    )?));
    ctx.subagent_supervisor
        .set_parent_registry(parent_reg.clone());

    // Register sibling @auditor before spawning on-device @researcher.
    let (_aud_tid, auditor_sid, _aud_cancel, _aud_prompt) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Auditor".to_owned(),
            prompt: "Await sibling findings".to_owned(),
            model_tier: CHILD_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );
    let auditor_id_str = auditor_sid.to_string();

    let local_backend: Arc<dyn InferenceBackend> = Arc::new(LocalMessagingSubagentBackend::new());
    ctx.subagent_supervisor
        .set_backend(Arc::clone(&local_backend));

    // Verify policy.subagent_allowed_tools opt-in ALSO retains send_message + list_agents even without @handle cues in task_prompt!
    let mut explicit_policy = policy;
    explicit_policy
        .subagent_allowed_tools
        .insert(TOOL_NAME_SEND_MESSAGE.to_owned());
    explicit_policy
        .subagent_allowed_tools
        .insert(TOOL_NAME_LIST_AGENTS.to_owned());
    let (allowed_loop, sys) = ctx.subagent_supervisor.build_child_subagent_loop(
        (PARENT_RUN_ID_A, "sub_allowed_check"),
        4,
        Some(explicit_policy),
        None,
        local_backend.as_ref(),
    );
    assert!(
        allowed_loop
            .registry()
            .get(&ToolName::new(TOOL_NAME_SEND_MESSAGE))
            .is_some()
    );
    assert!(
        sys.contains(TOOL_NAME_SEND_MESSAGE) && sys.contains(TOOL_NAME_LIST_AGENTS),
        "Zone-0 system prompt must retain send_message and list_agents under subagent_allowed_tools: {sys}"
    );

    let spawn_tool = parent_reg
        .get(&ToolName::new("spawn_subagent"))
        .ok_or("missing spawn_subagent")?;
    let spawn_res = spawn_tool
        .execute(&json!({
            "role": "Researcher",
            "prompt": "Check active siblings and coordinate with @auditor and @parent before finishing.",
            "wait": true,
            "max_steps": 4
        }))
        .await?;
    let researcher_id = spawn_res["subagent_id"]
        .as_str()
        .ok_or("missing researcher subagent_id")?;
    if spawn_res["status"] == json!("spawned") {
        let manage_tool = parent_reg
            .get(&ToolName::new("manage_tasks"))
            .ok_or("missing manage_tasks")?;
        let wait_res = manage_tool
            .execute(&json!({
                "action": "wait_for",
                "id": "@researcher",
                "timeout_ms": 5000
            }))
            .await?;
        assert!(
            wait_res["status"] == json!("completed")
                || ctx.subagent_supervisor.run_status(researcher_id)
                    == Some(SubagentOutcomeStatus::Completed),
            "expected @researcher to complete, got wait_res={wait_res}, spawn_res={spawn_res}"
        );
    } else {
        assert_eq!(spawn_res["status"], json!("completed"));
    }

    let auditor_msgs = ctx
        .inbox
        .drain_messages(&auditor_id_str, "auditor_check", TEST_START_MS);
    assert!(
        auditor_msgs.iter().any(|m| matches!(
            m,
            AgentInboxMessage::PeerAgentMessage { content, .. }
                if content == "Sibling invariant verified"
        )),
        "expected sibling PeerAgentMessage in @auditor inbox, got {auditor_msgs:?}"
    );

    let parent_msgs = ctx
        .inbox
        .drain_messages(PARENT_RUN_ID_A, "parent_check", TEST_START_MS);
    assert!(
        parent_msgs.iter().any(|m| matches!(
            m,
            AgentInboxMessage::PeerAgentMessage { content, .. }
                if content == "Parent progress ping"
        )),
        "expected @parent PeerAgentMessage in parent inbox, got {parent_msgs:?}"
    );

    // Verify Monty Python bridge `agent.list_agents()` and `agent.send_message(...)` work end-to-end!
    let py_tool = parent_reg
        .get(&ToolName::new("python"))
        .ok_or("missing python tool")?;
    let py_res = py_tool
        .execute(&json!({
            "code": "listing = agent.list_agents()\nsent = agent.send_message('@auditor', 'Hello from Monty Python agent bridge')\nprint(listing['count'], sent['delivered'], sent['resolved_handle'])"
        }))
        .await?;
    let py_stdout = py_res["stdout"].as_str().unwrap_or("");
    assert!(
        py_stdout.contains("True @auditor"),
        "expected Python agent.send_message to deliver to @auditor, got: {py_res}"
    );
    let auditor_py_msgs =
        ctx.inbox
            .drain_messages(&auditor_id_str, "auditor_py_check", TEST_START_MS);
    assert!(
        auditor_py_msgs.iter().any(|m| matches!(
            m,
            AgentInboxMessage::PeerAgentMessage { content, .. }
                if content == "Hello from Monty Python agent bridge"
        )),
        "expected Python bridge PeerAgentMessage in @auditor inbox, got {auditor_py_msgs:?}"
    );

    Ok(())
}

/// Gate-R regression test: Monty Python `agent.spawn`, `agents.spawn`, `agent.run`, and
/// `spawn_agent` MUST fail closed with `PermissionError` whenever `spawn_subagent` is absent
/// or disabled in the synced registry (e.g. inside a child subagent whose `spawn_subagent`
/// tool was stripped).
#[tokio::test]
async fn test_python_agent_spawn_fails_closed_when_spawn_subagent_stripped()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let mut policy = Policy::default_desktop();
    policy.active_workspace = Some(tmp.path().to_path_buf());
    let backend: Arc<dyn InferenceBackend> = Arc::new(LocalMessagingSubagentBackend::new());
    let mut restricted_reg = ToolRegistry::new(policy.clone());
    let mut py_tool = flm_agent::tools::PythonTool::new();
    py_tool.sync_from_registry(&restricted_reg);
    let py_tool = py_tool.with_inference_backend(Arc::clone(&backend));
    restricted_reg.register(py_tool)?;
    restricted_reg.sync_python_tool();

    let py = restricted_reg
        .get(&ToolName::new("python"))
        .ok_or("missing python tool")?;
    let probe_code = r#"
results = {}
for label, fn in [
    ("agent.spawn", lambda: agent.spawn("nested task", role="nested")),
    ("agents.spawn", lambda: agents.spawn("nested task", role="nested")),
    ("agent.run", lambda: agent.run("nested task", role="nested")),
    ("spawn_agent", lambda: spawn_agent("nested task", role="nested")),
]:
    try:
        fn()
        results[label] = "ALLOWED"
    except PermissionError as exc:
        results[label] = f"DENIED:{exc}"
results
"#;
    let out = py.execute(&json!({ "code": probe_code })).await?;
    let res_obj = out["result"]
        .as_object()
        .ok_or_else(|| format!("expected dict result from probe, got {out}"))?;
    for label in ["agent.spawn", "agents.spawn", "agent.run", "spawn_agent"] {
        let val = res_obj
            .get(label)
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        assert!(
            val.starts_with("DENIED:") && val.contains("spawn_subagent"),
            "expected {label} to fail closed with PermissionError naming spawn_subagent, got {val:?} (full={out})"
        );
    }

    // Also verify disabling an already-registered `spawn_subagent` revokes Python spawning.
    let mut disabled_reg = ToolRegistry::new(policy.clone());
    let ctx = disabled_reg.execution_context().clone();
    let spawn = flm_agent::tools::SpawnSubagentTool::new(policy.clone(), policy.auto_approve)
        .with_execution_context(ctx);
    disabled_reg.register(spawn)?;
    disabled_reg.register(flm_agent::tools::PythonTool::new().with_inference_backend(backend))?;
    disabled_reg.set_tool_enabled("spawn_subagent", false);
    let py_disabled = disabled_reg
        .get(&ToolName::new("python"))
        .ok_or("missing python tool")?;
    let disabled_out = py_disabled
        .execute(&json!({
            "code": "try:\n    agent.spawn('nested')\n    status = 'ALLOWED'\nexcept PermissionError:\n    status = 'DENIED'\nstatus"
        }))
        .await?;
    assert_eq!(
        disabled_out["result"].as_str(),
        Some("DENIED"),
        "expected disabled spawn_subagent to deny agent.spawn, got {disabled_out}"
    );

    // Also verify policy.overrides Decision::Deny revokes Python spawning even while registered.
    let mut deny_policy = Policy::default_desktop();
    deny_policy.active_workspace = Some(tmp.path().to_path_buf());
    deny_policy.overrides.insert(
        ToolName::new("spawn_subagent"),
        flm_agent::policy::Decision::Deny,
    );
    let mut denied_reg = ToolRegistry::new(deny_policy.clone());
    let deny_ctx = denied_reg.execution_context().clone();
    let deny_spawn = flm_agent::tools::SpawnSubagentTool::new(
        deny_policy.clone(),
        deny_policy.auto_approve.clone(),
    )
    .with_execution_context(deny_ctx);
    denied_reg.register(deny_spawn)?;
    denied_reg.register(
        flm_agent::tools::PythonTool::new()
            .with_inference_backend(Arc::new(LocalMessagingSubagentBackend::new())),
    )?;
    denied_reg.sync_python_tool();
    let py_denied = denied_reg
        .get(&ToolName::new("python"))
        .ok_or("missing python tool")?;
    let override_out = py_denied
        .execute(&json!({
            "code": "out = {}\nfor k, f in [('spawn', lambda: agent.spawn('nested')), ('run', lambda: agent.run('nested'))]:\n    try:\n        f()\n        out[k] = 'ALLOWED'\n    except PermissionError:\n        out[k] = 'DENIED'\nout"
        }))
        .await?;
    assert_eq!(
        override_out["result"]["spawn"].as_str(),
        Some("DENIED"),
        "expected policy.overrides Deny to block agent.spawn, got {override_out}"
    );
    assert_eq!(
        override_out["result"]["run"].as_str(),
        Some("DENIED"),
        "expected policy.overrides Deny to block agent.run, got {override_out}"
    );
    Ok(())
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for L158.A.1 (`send_message` & `list_agents` `#[llm_tool]` endpoints and
//! authentic `sender_model_id`) and L158.A.2 (slugified `@<role>` subagent handles, universal
//! handle resolution, and `manage_tasks(action="send_input")` mailbox routing).

use std::{collections::HashSet, time::Duration};

use flm_agent::{
    AgentInboxMessage, AsyncExecutionContext, ManageTasksTool, Permission, Policy,
    ReportToParentArgs, SpawnSubagentTool, SubagentOutcomeStatus, TOOL_NAME_LIST_AGENTS,
    TOOL_NAME_SEND_MESSAGE, Tool, ToolError, ToolGroup, ToolIdempotencyClass, ToolRegistry,
    inbox::{AsyncToolLaunchSpec, ToolCallOutcome},
    mailbox::{AgentDirectoryEntry, ListAgentsTool, SendAgentMessageTool},
    subagent::SubagentSpawnRequest,
};
use serde_json::json;

const PARENT_RUN_ID_A: &str = "run_11111111-1111-1111-1111-111111111111";
const PARENT_RUN_ID_B: &str = "run_22222222-2222-2222-2222-222222222222";
const PARENT_MODEL_ID: &str = "qwen3-32b-instruct";
const CHILD_MODEL_ID: &str = "gemma4-26b-a4b";
const TEST_SUBAGENT_MAX_STEPS: u32 = 4;
const TEST_START_MS: u64 = 1_700_000_000_000;
const TEST_TASK_SLEEP_MS: u64 = 5_000;

#[test]
fn test_l158_a1_builtin_tool_catalog_and_registry_wiring() -> Result<(), Box<dyn std::error::Error>>
{
    assert_eq!(
        ToolGroup::for_tool_name(TOOL_NAME_SEND_MESSAGE),
        ToolGroup::SubagentsAndTasks,
        "ToolGroup::for_tool_name(send_message) must be SubagentsAndTasks"
    );
    assert_eq!(
        ToolGroup::for_tool_name(TOOL_NAME_LIST_AGENTS),
        ToolGroup::SubagentsAndTasks,
        "ToolGroup::for_tool_name(list_agents) must be SubagentsAndTasks"
    );
    assert!(
        flm_config::ALL_BUILTIN_TOOL_NAMES.contains(&TOOL_NAME_SEND_MESSAGE),
        "flm_config::ALL_BUILTIN_TOOL_NAMES must include send_message"
    );
    assert!(
        flm_config::ALL_BUILTIN_TOOL_NAMES.contains(&TOOL_NAME_LIST_AGENTS),
        "flm_config::ALL_BUILTIN_TOOL_NAMES must include list_agents"
    );

    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let send_tool = registry
        .get(&flm_agent::ToolName::new(TOOL_NAME_SEND_MESSAGE))
        .ok_or("missing send_message in ToolRegistry::with_builtins")?;
    assert_ne!(send_tool.spec().description, "");
    let list_tool = registry
        .get(&flm_agent::ToolName::new(TOOL_NAME_LIST_AGENTS))
        .ok_or("missing list_agents in ToolRegistry::with_builtins")?;
    assert_ne!(list_tool.spec().description, "");
    Ok(())
}

#[tokio::test]
async fn test_l158_a1_and_a2_spawn_subagent_role_handles_and_list_agents()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    // Register parent A with an authentic non-default model ID.
    let registered_parent_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID_A,
        "@primary",
        "primary",
        None,
        PARENT_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(registered_parent_handle, "@primary");

    let allowed_perms = HashSet::from([Permission::Pure, Permission::ReadLocal]);
    let spawn_tool_a = SpawnSubagentTool::new(Policy::default_desktop(), allowed_perms.clone())
        .with_execution_context(ctx.clone())
        .with_async_runtime(ctx.runtime.clone(), PARENT_RUN_ID_A);

    let parsed1 = spawn_tool_a
        .execute(&json!({
            "prompt": "Audit crate flm-agent for unsafe blocks",
            "role": "Security Auditor",
            "wait_for_completion": false
        }))
        .await?;
    assert_eq!(parsed1["status"], json!("spawned"));
    assert_eq!(parsed1["role_handle"], json!("@security-auditor"));
    assert_eq!(parsed1["handle"], json!("@security-auditor"));
    let child1_run_id = parsed1["subagent_id"]
        .as_str()
        .ok_or("missing child1 subagent_id")?
        .to_owned();

    let parsed2 = spawn_tool_a
        .execute(&json!({
            "prompt": "Audit crate flm-exec for sandbox escapes",
            "role": "Security Auditor",
            "wait_for_completion": false
        }))
        .await?;
    assert_eq!(parsed2["status"], json!("spawned"));
    assert_eq!(parsed2["role_handle"], json!("@security-auditor-2"));
    assert_eq!(parsed2["handle"], json!("@security-auditor-2"));
    let child2_run_id = parsed2["subagent_id"]
        .as_str()
        .ok_or("missing child2 subagent_id")?
        .to_owned();

    // Spawn a subagent with the same role under parent B: per-parent scoping must assign @security-auditor.
    let mut ctx_b = ctx.clone();
    ctx_b.run_id = PARENT_RUN_ID_B.to_owned();
    let spawn_tool_b = SpawnSubagentTool::new(Policy::default_desktop(), allowed_perms)
        .with_execution_context(ctx_b)
        .with_async_runtime(ctx.runtime.clone(), PARENT_RUN_ID_B);
    let parsed_b = spawn_tool_b
        .execute(&json!({
            "prompt": "Independent parent B security audit",
            "role": "Security Auditor",
            "wait_for_completion": false
        }))
        .await?;
    assert_eq!(parsed_b["role_handle"], json!("@security-auditor"));

    // Send an unread message to child 1 so list_agents reports unread_inbox_count == 1.
    let send_tool_a = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(PARENT_RUN_ID_A);
    let send_json = send_tool_a.execute_sync(&json!({
        "to": "@security-auditor",
        "message": "Check crates/flm-agent/src/inbox first"
    }))?;
    assert_eq!(send_json["delivered"], json!(true));
    assert_eq!(send_json["resolved_agent_id"], json!(child1_run_id));
    assert_eq!(send_json["sender_model_id"], json!(PARENT_MODEL_ID));

    // Complete child 2 so we can test include_completed filtering in ListAgentsTool.
    let completed = ctx.subagent_supervisor.record_report_to_parent(
        &child2_run_id,
        ReportToParentArgs {
            status: SubagentOutcomeStatus::Completed,
            summary: "No sandbox escapes found".to_owned(),
            key_findings: vec!["All paths verified".to_owned()],
            modified_files: Vec::new(),
            artifacts: Vec::new(),
        },
    )?;
    assert_eq!(completed.status, SubagentOutcomeStatus::Completed);

    let list_tool_a = ListAgentsTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_parent_id(PARENT_RUN_ID_A);

    // Active-only listing (include_completed = false) must omit completed child 2.
    let active_json = list_tool_a.execute_sync(&json!({ "include_completed": false }))?;
    let active_agents = active_json["agents"]
        .as_array()
        .ok_or("agents must be an array")?;
    assert!(
        active_agents
            .iter()
            .any(|entry| entry["agent_id"] == json!(child1_run_id)
                && entry["handle"] == json!("@security-auditor")
                && entry["unread_inbox_count"] == json!(1)
                && entry["state"] == json!("running")),
        "active listing must include running @security-auditor with unread_inbox_count=1: {active_json}"
    );
    assert!(
        !active_agents
            .iter()
            .any(|entry| entry["agent_id"] == json!(child2_run_id)),
        "active listing with include_completed=false must exclude completed child2"
    );

    // Listing with include_completed = true must include completed child 2.
    let all_json = list_tool_a.execute_sync(&json!({ "include_completed": true }))?;
    let all_agents = all_json["agents"]
        .as_array()
        .ok_or("agents must be an array")?;
    assert!(
        all_agents
            .iter()
            .any(|entry| entry["agent_id"] == json!(child2_run_id)
                && entry["handle"] == json!("@security-auditor-2")
                && entry["state"] == json!("completed")),
        "include_completed=true listing must include @security-auditor-2: {all_json}"
    );

    Ok(())
}

#[tokio::test]
async fn test_l158_a1_send_message_universal_handle_resolution_and_authentic_model_id()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    let parent_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID_A,
        "@primary",
        "primary",
        None,
        PARENT_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(parent_handle, "@primary");

    let (_task_id, sub_id, _cancel_token, identity_prompt) =
        ctx.subagent_supervisor.spawn_subagent(
            &ctx.runtime,
            SubagentSpawnRequest {
                parent_run_id: PARENT_RUN_ID_A.to_owned(),
                role: "Auditor".to_owned(),
                prompt: "Inspect memory layout".to_owned(),
                model_tier: CHILD_MODEL_ID.into(),
                max_steps: TEST_SUBAGENT_MAX_STEPS,
                started_at_ms: TEST_START_MS,
                parent_task_id: None,
            },
        );
    assert!(identity_prompt.contains("<subagent_identity>"));
    let assigned_handle = ctx
        .subagent_supervisor
        .role_handle_for_run(sub_id.as_str())
        .ok_or("missing role_handle for spawned subagent")?;
    assert_eq!(assigned_handle, "@auditor");
    let child_sub_id_str = sub_id.to_string();
    let bare_hex = child_sub_id_str.trim_start_matches("sub_").to_owned();

    let send_tool = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(PARENT_RUN_ID_A);

    let candidate_handles = [
        "@auditor".to_owned(),
        "auditor".to_owned(),
        child_sub_id_str.clone(),
        format!("agent_{bare_hex}"),
        format!("run_{bare_hex}"),
        format!("conv_{bare_hex}"),
        bare_hex,
    ];

    for (idx, handle) in candidate_handles.iter().enumerate() {
        let steer_mode = if idx % 2 == 1 {
            "preempt_in_flight_turn"
        } else {
            "coalesce_next_turn"
        };
        let payload = format!("directive #{idx} via {handle}");
        let out_json = send_tool.execute_sync(&json!({
            "to": handle,
            "message": payload,
            "steer_mode": steer_mode
        }))?;
        assert_eq!(out_json["delivered"], json!(true));
        assert_eq!(out_json["resolved_agent_id"], json!(child_sub_id_str));
        assert_eq!(out_json["sender_model_id"], json!(PARENT_MODEL_ID));

        let drained = ctx
            .inbox
            .await_next_wakeup(&child_sub_id_str, "turn_1", TEST_START_MS)
            .await;
        assert_eq!(drained.len(), 1);
        match &drained[0] {
            AgentInboxMessage::PeerAgentMessage {
                sender_id,
                sender_model_id,
                content,
                interrupt,
                mode,
            } => {
                assert_eq!(sender_id, PARENT_RUN_ID_A);
                assert_eq!(
                    sender_model_id, PARENT_MODEL_ID,
                    "sender_model_id must reflect authentic model ID rather than hardcoded edge0-8b"
                );
                assert_eq!(content, &payload);
                assert_eq!(*interrupt, idx % 2 == 1);
                assert_eq!(
                    *mode,
                    if idx % 2 == 1 {
                        flm_agent::SteerMode::Interrupt
                    } else {
                        flm_agent::SteerMode::AfterCurrentTool
                    }
                );
            }
            other => {
                return Err(format!("expected PeerAgentMessage, got {other:?}").into());
            }
        }
    }

    Ok(())
}

#[tokio::test]
async fn test_l158_a2_manage_tasks_send_input_routes_subagent_to_mailbox_and_fails_stdinless_task()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    let parent_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID_A,
        "@primary",
        "primary",
        None,
        PARENT_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(parent_handle, "@primary");

    let (_task_id, sub_id, _cancel_token, identity_prompt) =
        ctx.subagent_supervisor.spawn_subagent(
            &ctx.runtime,
            SubagentSpawnRequest {
                parent_run_id: PARENT_RUN_ID_A.to_owned(),
                role: "Auditor".to_owned(),
                prompt: "Audit authentication flow".to_owned(),
                model_tier: CHILD_MODEL_ID.into(),
                max_steps: TEST_SUBAGENT_MAX_STEPS,
                started_at_ms: TEST_START_MS,
                parent_task_id: None,
            },
        );
    assert!(identity_prompt.contains("<subagent_identity>"));
    let role_handle = ctx
        .subagent_supervisor
        .role_handle_for_run(sub_id.as_str())
        .ok_or("missing role_handle for spawned subagent")?;
    assert_eq!(role_handle, "@auditor");
    let child_sub_id_str = sub_id.to_string();

    let manage_tool = ManageTasksTool::new(ctx.runtime.clone(), ctx.timer_wheel.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_mailbox_hub(ctx.mailbox_hub.clone())
        .with_owner_run_id(PARENT_RUN_ID_A);

    // 1. manage_tasks(action="send_input", id="@auditor", ...) must route via AgentMailboxHub::send.
    let sub_json = manage_tool
        .execute(&json!({
            "action": "send_input",
            "id": "@auditor",
            "input": "switch to module B",
            "delivery_mode": "preempt_in_flight_turn"
        }))
        .await?;
    assert_eq!(sub_json["sent"], json!(true));
    assert_eq!(sub_json["id"], json!(child_sub_id_str));
    assert_eq!(sub_json["delivery_mode"], json!("preempt_in_flight_turn"));

    let drained = ctx
        .inbox
        .drain_messages(&child_sub_id_str, "turn_1", TEST_START_MS);
    assert_eq!(drained.len(), 1);
    match &drained[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            content,
            interrupt,
            mode,
        } => {
            assert_eq!(sender_id, PARENT_RUN_ID_A);
            assert_eq!(sender_model_id, PARENT_MODEL_ID);
            assert_eq!(content, "switch to module B");
            assert!(*interrupt);
            assert_eq!(*mode, flm_agent::SteerMode::Interrupt);
        }
        other => {
            return Err(format!("expected PeerAgentMessage in child inbox, got {other:?}").into());
        }
    }

    // 2. manage_tasks(action="send_input", id="sub_<hex>", ...) must also route to the subagent inbox.
    let sub_hex_json = manage_tool
        .execute(&json!({
            "action": "send_input",
            "id": child_sub_id_str,
            "input": "follow-up note",
            "delivery_mode": "queue_for_next_turn"
        }))
        .await?;
    assert_eq!(sub_hex_json["sent"], json!(true));
    let drained_second = ctx
        .inbox
        .drain_messages(&child_sub_id_str, "turn_2", TEST_START_MS);
    assert_eq!(drained_second.len(), 1);

    // 3. manage_tasks(action="send_input", id="task_<hex>", ...) on a task without an open stdin pipe
    // must fail loudly with ToolError::InvalidArgs instead of silently buffering.
    let outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: PARENT_RUN_ID_A.to_owned(),
                tool_name: "shell".to_owned(),
                args_json: r#"{"command":"sleep 5"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::ExternalSideEffect,
                run_async: true,
                started_at_ms: TEST_START_MS,
            },
            async {
                tokio::time::sleep(Duration::from_millis(TEST_TASK_SLEEP_MS)).await;
                Ok(json!({"exit_code": 0}))
            },
        )
        .await;
    let task_id_str = match outcome {
        ToolCallOutcome::PendingAsync { task_id, .. } => task_id.to_string(),
        other @ ToolCallOutcome::Completed { .. } => {
            return Err(format!("expected PendingAsync, got {other:?}").into());
        }
    };

    let task_res = manage_tool
        .execute(&json!({
            "action": "send_input",
            "id": task_id_str,
            "input": "y\n"
        }))
        .await;
    match task_res {
        Err(ToolError::InvalidArgs { reason, .. }) => {
            assert!(
                reason.contains("has no open stdin pipe")
                    || reason.contains("does not have an open ChildStdin pipe"),
                "unexpected InvalidArgs reason: {reason}"
            );
        }
        other => {
            return Err(format!(
                "expected Err(ToolError::InvalidArgs) for stdin-less task, got {other:?}"
            )
            .into());
        }
    }

    Ok(())
}

#[tokio::test]
async fn test_l158_a1_child_to_sibling_and_cross_trajectory_send_message_delivery()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    // Spawn two sibling subagents under PARENT_RUN_ID_A: @planner and @verifier.
    let (_t1, planner_id, _c1, _p1) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Planner".to_owned(),
            prompt: "Draft implementation plan".to_owned(),
            model_tier: CHILD_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );
    let (_t2, verifier_id, _c2, _p2) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Verifier".to_owned(),
            prompt: "Verify implementation plan".to_owned(),
            model_tier: PARENT_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );

    let planner_id_str = planner_id.to_string();
    let verifier_id_str = verifier_id.to_string();

    // 1. Child-to-sibling send_message using @verifier from @planner's perspective.
    let sibling_send_tool = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime.clone())
        .with_sender_id(&planner_id_str);
    let sibling_res = sibling_send_tool.execute_sync(&json!({
        "to": "@verifier",
        "content": "Plan ready in section 2; please verify invariants.",
        "mode": "after_current_tool"
    }))?;
    assert_eq!(sibling_res["delivered"], json!(true));
    assert_eq!(sibling_res["resolved_agent_id"], json!(verifier_id_str));
    assert_eq!(sibling_res["resolved_handle"], json!("@verifier"));
    assert_eq!(sibling_res["sender_id"], json!(planner_id_str));
    assert_eq!(sibling_res["sender_model_id"], json!(CHILD_MODEL_ID));
    assert_eq!(sibling_res["mode"], json!("after_current_tool"));

    let verifier_inbox = ctx
        .inbox
        .drain_messages(&verifier_id_str, "turn_sibling", TEST_START_MS);
    assert_eq!(verifier_inbox.len(), 1);
    match &verifier_inbox[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            content,
            interrupt,
            mode,
        } => {
            assert_eq!(sender_id, &planner_id_str);
            assert_eq!(sender_model_id, CHILD_MODEL_ID);
            assert_eq!(
                content,
                "Plan ready in section 2; please verify invariants."
            );
            assert!(!interrupt);
            assert_eq!(*mode, flm_agent::SteerMode::AfterCurrentTool);
        }
        other => {
            return Err(
                format!("expected PeerAgentMessage in sibling inbox, got {other:?}").into(),
            );
        }
    }

    // 2. Cross-trajectory send_message delivery into AgentInbox.
    let peer_traj_id = "conv_peer_trajectory_99";
    ctx.mailbox_hub
        .register_trajectory(flm_agent::mailbox::IntrospectedTrajectoryRecord {
            trajectory_id: peer_traj_id.to_owned(),
            parent_trajectory_id: None,
            title: "Peer Trajectory Session".to_owned(),
            active_model_id: PARENT_MODEL_ID.to_owned(),
            models_used: vec![PARENT_MODEL_ID.to_owned()],
            turns: Vec::new(),
        });
    let cross_res = sibling_send_tool.execute_sync(&json!({
        "to": peer_traj_id,
        "content": "Cross-trajectory note from planner subagent",
        "mode": "note"
    }))?;
    assert_eq!(cross_res["delivered"], json!(true));
    assert_eq!(cross_res["resolved_agent_id"], json!(peer_traj_id));
    assert_eq!(cross_res["mode"], json!("note"));
    assert_eq!(cross_res["interrupt"], json!(false));

    let peer_traj_inbox = ctx
        .inbox
        .drain_messages(peer_traj_id, "turn_cross", TEST_START_MS);
    assert_eq!(peer_traj_inbox.len(), 1);
    match &peer_traj_inbox[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            content,
            interrupt,
            mode,
        } => {
            assert_eq!(sender_id, &planner_id_str);
            assert_eq!(sender_model_id, CHILD_MODEL_ID);
            assert_eq!(content, "Cross-trajectory note from planner subagent");
            assert!(!interrupt);
            assert_eq!(*mode, flm_agent::SteerMode::Note);
        }
        other => {
            return Err(
                format!("expected PeerAgentMessage in trajectory inbox, got {other:?}").into(),
            );
        }
    }

    Ok(())
}

#[tokio::test]
async fn test_l158_a1_model_override_allowlist_enforcement_and_steer_mode_unification()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());
    ctx.mailbox_hub
        .set_allowed_models(vec![PARENT_MODEL_ID.to_owned(), CHILD_MODEL_ID.to_owned()]);

    let (_task_id, sub_id, _cancel, _prompt) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Worker".to_owned(),
            prompt: "Run checks".to_owned(),
            model_tier: CHILD_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );
    let sub_id_str = sub_id.to_string();

    let send_tool = SendAgentMessageTool::new(ctx.mailbox_hub.clone())
        .with_subagent_supervisor(ctx.subagent_supervisor.clone())
        .with_runtime(ctx.runtime)
        .with_sender_id(PARENT_RUN_ID_A);

    // 1. Allowed model_override succeeds and records model_override in response.
    let ok_json = send_tool.execute_sync(&json!({
        "to": "@worker",
        "content": "Switch to high-capacity model for synthesis",
        "mode": "next_turn",
        "model_override": PARENT_MODEL_ID
    }))?;
    assert_eq!(ok_json["delivered"], json!(true));
    assert_eq!(ok_json["resolved_agent_id"], json!(sub_id_str));
    assert_eq!(ok_json["model_override"], json!(PARENT_MODEL_ID));
    assert_eq!(ok_json["mode"], json!("next_turn"));

    // 2. Disallowed model_override is rejected with ToolError::InvalidArgs.
    let err_res = send_tool.execute_sync(&json!({
        "to": "@worker",
        "content": "Try unauthorized model",
        "model_override": "unauthorized-cloud-999b"
    }));
    match err_res {
        Err(ToolError::InvalidArgs { reason, .. }) => {
            assert!(
                reason.contains("unauthorized-cloud-999b"),
                "expected disallowed model name in error reason: {reason}"
            );
        }
        other => {
            return Err(format!(
                "expected Err(ToolError::InvalidArgs) for disallowed model_override, got {other:?}"
            )
            .into());
        }
    }

    // 3. Verify 4-variant SteerMode unification across mailbox::SteerMode and prompts::SteerMode.
    for (token, expected_mailbox, expected_prompt) in [
        (
            "interrupt",
            flm_agent::SteerMode::Interrupt,
            flm_agent::prompts::SteerMode::Interrupt,
        ),
        (
            "after_current_tool",
            flm_agent::SteerMode::AfterCurrentTool,
            flm_agent::prompts::SteerMode::AfterCurrentTool,
        ),
        (
            "next_turn",
            flm_agent::SteerMode::NextTurn,
            flm_agent::prompts::SteerMode::NextTurn,
        ),
        (
            "note",
            flm_agent::SteerMode::Note,
            flm_agent::prompts::SteerMode::NextTurn,
        ),
    ] {
        let parsed_prompt = flm_agent::prompts::parse_steer_mode(token)?;
        assert_eq!(parsed_prompt, expected_prompt);
        let converted_prompt: flm_agent::prompts::SteerMode = expected_mailbox.into();
        assert_eq!(converted_prompt, expected_prompt);
    }

    let initial_msgs = ctx
        .inbox
        .drain_messages(&sub_id_str, "turn_initial", TEST_START_MS);
    assert_eq!(initial_msgs.len(), 1);
    match &initial_msgs[0] {
        AgentInboxMessage::PeerAgentMessage { mode, .. } => {
            assert_eq!(*mode, flm_agent::SteerMode::NextTurn);
        }
        other => return Err(format!("expected PeerAgentMessage, got {other:?}").into()),
    }

    // 4. Verify end-to-end delivery of all 4 SteerMode variants through send_message into AgentInbox.
    for (mode_str, expected_mode, expected_interrupt) in [
        ("interrupt", flm_agent::SteerMode::Interrupt, true),
        (
            "after_current_tool",
            flm_agent::SteerMode::AfterCurrentTool,
            false,
        ),
        ("next_turn", flm_agent::SteerMode::NextTurn, false),
        ("note", flm_agent::SteerMode::Note, false),
    ] {
        let res = send_tool.execute_sync(&json!({
            "to": "@worker",
            "content": format!("Testing mode {mode_str}"),
            "mode": mode_str,
        }))?;
        assert_eq!(res["delivered"], json!(true));
        assert_eq!(res["mode"], json!(mode_str));
        assert_eq!(res["interrupt"], json!(expected_interrupt));

        let msgs =
            ctx.inbox
                .drain_messages(&sub_id_str, &format!("turn_{mode_str}"), TEST_START_MS);
        assert_eq!(
            msgs.len(),
            1,
            "expected 1 message in inbox for mode {mode_str}"
        );
        match &msgs[0] {
            AgentInboxMessage::PeerAgentMessage {
                mode,
                interrupt,
                content,
                ..
            } => {
                assert_eq!(*mode, expected_mode, "mismatched SteerMode for {mode_str}");
                assert_eq!(
                    *interrupt, expected_interrupt,
                    "mismatched interrupt for {mode_str}"
                );
                assert!(content.contains(mode_str));
            }
            other => return Err(format!("expected PeerAgentMessage, got {other:?}").into()),
        }
    }

    Ok(())
}

#[test]
fn test_l158_a1_list_agents_default_exclude_completed_status_filter_and_budget_guard()
-> Result<(), Box<dyn std::error::Error>> {
    let hub = flm_agent::mailbox::AgentMailboxHub::new(flm_agent::mailbox::ToolOutputBudgetGuard {
        max_output_bytes: 220,
    });
    let h1 = hub.register_agent(AgentDirectoryEntry::new(
        "sub_active_01",
        "@researcher",
        "Researcher",
        Some(PARENT_RUN_ID_A.to_owned()),
        CHILD_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(h1, "@researcher");
    let h2 = hub.register_agent(AgentDirectoryEntry::new(
        "sub_done_02",
        "@writer",
        "Writer",
        Some(PARENT_RUN_ID_A.to_owned()),
        PARENT_MODEL_ID,
        "completed",
        TEST_START_MS,
    ));
    assert_eq!(h2, "@writer");

    let list_tool = ListAgentsTool::new(hub.clone());

    // 1. Default args `{}` must default `include_completed` to `false` (returning only active agents).
    let default_json = list_tool.execute_sync(&json!({}))?;
    assert_eq!(default_json["count"], json!(1));
    let default_agents = default_json["agents"]
        .as_array()
        .ok_or("agents must be an array")?;
    assert_eq!(default_agents[0]["handle"], json!("@researcher"));

    // 2. Passing `status_filter: "completed"` implies `include_completed` and filters to completed agents.
    let completed_json = list_tool.execute_sync(&json!({
        "status_filter": "completed"
    }))?;
    assert_eq!(completed_json["count"], json!(1));
    let completed_agents = completed_json["agents"]
        .as_array()
        .ok_or("agents must be an array")?;
    assert_eq!(completed_agents[0]["handle"], json!("@writer"));

    // 3. ToolOutputBudgetGuard truncation metadata is surfaced on both ListAgentsTool and SendAgentMessageTool.
    for idx in 0..4 {
        let _h = hub.register_agent(AgentDirectoryEntry::new(
            format!("sub_extra_{idx}"),
            format!("@extra-worker-{idx}"),
            format!("Extra Worker Role With Long Description #{idx}"),
            Some(PARENT_RUN_ID_A.to_owned()),
            PARENT_MODEL_ID,
            "completed",
            TEST_START_MS,
        ));
    }
    let full_json = list_tool.execute_sync(&json!({ "include_completed": true }))?;
    assert_eq!(full_json["was_truncated"], json!(true));
    assert!(
        full_json["skipped_bytes"].as_u64().unwrap_or(0) > 0,
        "expected skipped_bytes > 0 when list_agents output exceeds budget_guard: {full_json}"
    );

    let send_tool = SendAgentMessageTool::new(hub).with_sender_id(PARENT_RUN_ID_A);
    let long_body = "X".repeat(1024);
    let send_json = send_tool.execute_sync(&json!({
        "to": "@researcher",
        "content": long_body
    }))?;
    assert_eq!(send_json["was_truncated"], json!(true));
    assert!(
        send_json["skipped_bytes"].as_u64().unwrap_or(0) > 0,
        "expected skipped_bytes > 0 when send_message content exceeds budget_guard: {send_json}"
    );

    Ok(())
}

#[tokio::test]
async fn test_l158_a2_runtime_status_and_trajectory_search_expose_role_handles()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID_A);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    let (_task_id, sub_id, _cancel, _prompt) = ctx.subagent_supervisor.spawn_subagent(
        &ctx.runtime,
        SubagentSpawnRequest {
            parent_run_id: PARENT_RUN_ID_A.to_owned(),
            role: "Kernel Profiler".to_owned(),
            prompt: "Profile SIMD kernels".to_owned(),
            model_tier: CHILD_MODEL_ID.into(),
            max_steps: TEST_SUBAGENT_MAX_STEPS,
            started_at_ms: TEST_START_MS,
            parent_task_id: None,
        },
    );
    let sub_id_str = sub_id.to_string();

    let sub_index = flm_agent::tools::ConversationHistoryIndex::with_trajectory_id(
        flm_agent::tools::TrajectoryId::new(sub_id_str.clone()),
    );
    sub_index.add_turn("assistant", "SIMD dot product latency is 14 us");

    let handle = flm_agent::tools::RuntimeIntrospectionHandle::new(ctx.history_index.clone())
        .with_supervisor(ctx.subagent_supervisor.clone())
        .with_mailbox_hub(ctx.mailbox_hub);
    handle.register_trajectory(
        flm_agent::tools::TrajectoryId::new(sub_id_str.clone()),
        sub_index,
    );

    // 1. RuntimeStatusTool must include `handle: "@kernel-profiler"` on RunningAgentSummary.
    let status_tool = flm_agent::tools::RuntimeStatusTool::new(handle.clone());
    let status_val = status_tool.execute_sync(&json!({ "include_agents": true }))?;
    let running_agents = status_val["running_agents"]
        .as_array()
        .ok_or("running_agents must be an array")?;
    assert_eq!(running_agents.len(), 1);
    assert_eq!(running_agents[0]["subagent_id"], json!(sub_id_str));
    assert_eq!(running_agents[0]["handle"], json!("@kernel-profiler"));

    // 2. TrajectorySearchTool must resolve `trajectory_id: "@kernel-profiler"` to the subagent's trajectory.
    let search_tool = flm_agent::tools::TrajectorySearchTool::new(handle);
    let search_val = search_tool.execute_sync(&json!({
        "query": "SIMD dot product",
        "scope": "subagents",
        "trajectory_id": "@kernel-profiler"
    }))?;
    assert_eq!(search_val["count"], json!(1));
    assert_eq!(search_val["results"][0]["trajectory_id"], json!(sub_id_str));

    // 3. GrepTrajectoriesTool and ReadTrajectorySliceTool must resolve `@kernel-profiler`, `sub_<hex>`, and `traj_<sub_hex>`, and support regex patterns.
    ctx.subagent_supervisor
        .mailbox_hub()
        .ok_or("missing mailbox_hub")?
        .record_turn(
            &sub_id_str,
            "assistant",
            CHILD_MODEL_ID,
            "SIMD dot product latency is 14 us on AVX-512",
        );
    let grep_tool = flm_agent::mailbox::GrepTrajectoriesTool::new(
        ctx.subagent_supervisor
            .mailbox_hub()
            .ok_or("missing mailbox_hub")?,
    );
    let grep_by_handle = grep_tool.execute_sync(&json!({
        "query": r"latency is \d+\s*us",
        "trajectory_id": "@kernel-profiler",
        "limit": 5
    }))?;
    let grep_out = grep_by_handle["output"]
        .as_str()
        .ok_or("missing grep output")?;
    assert!(
        grep_out.contains("14 us on AVX-512") && grep_out.contains("offset="),
        "grep_trajectories must match regex by @role handle: {grep_out}"
    );

    let slice_tool = flm_agent::mailbox::ReadTrajectorySliceTool::new(
        ctx.subagent_supervisor
            .mailbox_hub()
            .ok_or("missing mailbox_hub")?,
    );
    for target in [
        "@kernel-profiler",
        &sub_id_str,
        &format!("traj_{sub_id_str}"),
    ] {
        let slice_val = slice_tool.execute_sync(&json!({
            "trajectory_id": target,
            "start_byte_offset": 0
        }))?;
        let slice_content = slice_val["content"]
            .as_str()
            .ok_or("missing slice content")?;
        assert!(
            slice_content.contains("14 us on AVX-512"),
            "read_trajectory_slice must resolve '{target}': {slice_content}"
        );
    }

    Ok(())
}

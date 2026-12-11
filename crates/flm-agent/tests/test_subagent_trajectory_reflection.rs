// verification-level: V2
//! In-depth integration tests for Subagent IDs, `@<role>` Handles, Inter-Agent Messaging,
//! Trajectory Reflection (`list_trajectories`, `grep_trajectories`, `read_trajectory_slice`),
//! and Tool execution.
#![forbid(unsafe_code)]

use std::collections::HashSet;

use flm_agent::{
    AgentInboxMessage, AsyncExecutionContext, Permission, Policy, SpawnSubagentTool, Tool,
    mailbox::{
        AgentDirectoryEntry, GrepTrajectoriesTool, ListAgentsTool, ListTrajectoriesTool,
        ReadTrajectorySliceTool, SendAgentMessageTool,
    },
};
use serde_json::json;

const PARENT_RUN_ID: &str = "run_99999999-9999-9999-9999-999999999999";
const PARENT_MODEL_ID: &str = "qwen3-32b-instruct";
const TEST_START_MS: u64 = 1_700_000_000_000;

#[tokio::test]
async fn test_subagent_role_handles_and_trajectory_listing()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    // Register primary parent
    let primary_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID,
        "@primary",
        "primary",
        None,
        PARENT_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(primary_handle, "@primary");

    let allowed_perms = HashSet::from([Permission::Pure, Permission::ReadLocal]);
    let spawn_tool = SpawnSubagentTool::new(Policy::default_desktop(), allowed_perms)
        .with_execution_context(ctx.clone())
        .with_async_runtime(ctx.runtime.clone(), PARENT_RUN_ID);

    // Spawn 1st child: "Security Auditor" -> @security-auditor
    let res1 = spawn_tool
        .execute(&json!({
            "prompt": "Analyze flm-agent for memory leaks",
            "role": "Security Auditor",
            "wait_for_completion": false,
        }))
        .await?;
    assert_eq!(res1["status"], json!("spawned"));
    assert_eq!(res1["handle"], json!("@security-auditor"));
    let child1_id = res1["subagent_id"].as_str().unwrap().to_owned();

    // Spawn 2nd child with same role: "Security Auditor" -> collision disambiguated to @security-auditor-2
    let res2 = spawn_tool
        .execute(&json!({
            "prompt": "Second auditor for concurrency",
            "role": "Security Auditor",
            "wait_for_completion": false,
        }))
        .await?;
    assert_eq!(res2["status"], json!("spawned"));
    assert_eq!(res2["handle"], json!("@security-auditor-2"));
    let child2_id = res2["subagent_id"].as_str().unwrap().to_owned();

    // Spawn 3rd child with different role: "Fuzz Tester" -> @fuzz-tester
    let res3 = spawn_tool
        .execute(&json!({
            "prompt": "Run autarkie fuzzing",
            "role": "Fuzz Tester",
            "wait_for_completion": false,
        }))
        .await?;
    assert_eq!(res3["status"], json!("spawned"));
    assert_eq!(res3["handle"], json!("@fuzz-tester"));
    let child3_id = res3["subagent_id"].as_str().unwrap().to_owned();

    // Record turns into each trajectory
    ctx.mailbox_hub.record_turn(
        PARENT_RUN_ID,
        "user",
        PARENT_MODEL_ID,
        "Please spawn auditors and check safety.",
    );
    ctx.mailbox_hub.record_turn(
        &child1_id,
        "assistant",
        "gemma4-26b",
        "Found potentially unsafe buffer_overflow vulnerability in legacy C parser.",
    );
    ctx.mailbox_hub.record_turn(
        &child2_id,
        "assistant",
        "gemma4-26b",
        "Audited thread locks and atomic memory ordering.",
    );
    ctx.mailbox_hub.record_turn(
        &child3_id,
        "assistant",
        "qwen3-4b",
        "Generated 50,000 autarkie inputs with zero crashes.",
    );

    // Test ListTrajectoriesTool (emits formatted trajectory table in output)
    let list_trajectories_tool = ListTrajectoriesTool::new(ctx.mailbox_hub.clone());
    let list_res = list_trajectories_tool.execute_sync(&json!({}))?;
    let out_str = list_res["output"].as_str().expect("output string");
    assert!(out_str.contains("@primary"));
    assert!(out_str.contains("@security-auditor"));
    assert!(out_str.contains("@security-auditor-2"));
    assert!(out_str.contains("@fuzz-tester"));
    assert!(out_str.contains(&format!("trajectory_id={child1_id}")));

    // Test ListAgentsTool (emits structured agents array)
    let list_agents_tool = ListAgentsTool::new(ctx.mailbox_hub);
    let agents_res = list_agents_tool.execute_sync(&json!({}))?;
    let agents = agents_res["agents"].as_array().expect("agents array");
    assert!(agents.len() >= 4);

    let find_agent = |handle: &str| agents.iter().find(|a| a["handle"] == handle).cloned();
    let p_agent = find_agent("@primary").expect("primary agent found");
    assert_eq!(p_agent["role"], "primary");

    let c1_agent = find_agent("@security-auditor").expect("@security-auditor found");
    assert_eq!(c1_agent["agent_id"], child1_id);
    assert_eq!(c1_agent["trajectory_id"], format!("traj_{child1_id}"));

    let c2_agent = find_agent("@security-auditor-2").expect("@security-auditor-2 found");
    assert_eq!(c2_agent["agent_id"], child2_id);

    let c3_agent = find_agent("@fuzz-tester").expect("@fuzz-tester found");
    assert_eq!(c3_agent["agent_id"], child3_id);

    Ok(())
}

#[tokio::test]
async fn test_grep_and_slice_trajectories_with_handles() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    let child_id = "sub_abcdef0123456789";
    let vuln_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        child_id,
        "@vulnerability-scanner",
        "vulnerability-scanner",
        Some(PARENT_RUN_ID.to_owned()),
        "gemma4-26b",
        "running",
        TEST_START_MS,
    ));
    assert_eq!(vuln_handle, "@vulnerability-scanner");

    // Record multi-line turn content
    ctx.mailbox_hub.record_turn(
        child_id,
        "assistant",
        "gemma4-26b",
        "Line 1: Commencing deep scan of memory allocations.\nLine 2: Warning: Detected possible integer_overflow on buffer allocation.\nLine 3: Scan finished cleanly with 1 alert.",
    );

    let grep_tool = GrepTrajectoriesTool::new(ctx.mailbox_hub.clone());

    // 1. Grep by @<role> handle with case-insensitive regex
    let grep_handle_res = grep_tool.execute_sync(&json!({
        "query": "INTEGER_OVERFLOW",
        "trajectory_id": "@vulnerability-scanner",
    }))?;

    let output_str = grep_handle_res["output"].as_str().expect("output string");
    assert!(output_str.contains("Detected possible integer_overflow"));
    assert!(output_str.contains("offset="));

    // 2. Grep by sub_<hex> ID directly
    let grep_id_res = grep_tool.execute_sync(&json!({
        "query": "deep scan",
        "trajectory_id": child_id,
    }))?;
    let output_id_str = grep_id_res["output"].as_str().expect("output string");
    assert!(output_id_str.contains("Commencing deep scan"));

    // 3. Read trajectory slice with @<role> handle and byte offset pagination
    let slice_tool = ReadTrajectorySliceTool::new(ctx.mailbox_hub);
    let slice1 = slice_tool.execute_sync(&json!({
        "trajectory_id": "@vulnerability-scanner",
        "start_byte_offset": 0,
        "max_bytes": 50,
    }))?;

    let content1 = slice1["content"].as_str().unwrap();
    assert_ne!(content1, "");
    assert!(content1.len() <= 50);
    let next_offset = slice1["next_byte_offset"]
        .as_u64()
        .expect("next_byte_offset");
    assert!(next_offset > 0);
    assert_eq!(slice1["truncated"], true);

    // Read second slice using next_offset
    let slice2 = slice_tool.execute_sync(&json!({
        "trajectory_id": "@vulnerability-scanner",
        "start_byte_offset": next_offset,
        "max_bytes": 400,
    }))?;
    let content2 = slice2["content"].as_str().unwrap();
    assert_ne!(content2, "");

    // Combined text covers the warning
    let combined = format!("{content1}{content2}");
    assert!(combined.contains("Warning: Detected possible integer_overflow"));

    Ok(())
}

#[tokio::test]
async fn test_inter_agent_send_message_and_list_agents_by_handle()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = AsyncExecutionContext::new(PARENT_RUN_ID);
    ctx.subagent_supervisor
        .set_mailbox_hub(ctx.mailbox_hub.clone());

    // Register parent
    let primary_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        PARENT_RUN_ID,
        "@primary",
        "primary",
        None,
        PARENT_MODEL_ID,
        "running",
        TEST_START_MS,
    ));
    assert_eq!(primary_handle, "@primary");

    let child_id = "sub_9876543210fedcba";
    let opt_handle = ctx.mailbox_hub.register_agent(AgentDirectoryEntry::new(
        child_id,
        "@code-optimizer",
        "code-optimizer",
        Some(PARENT_RUN_ID.to_owned()),
        "gemma4-26b",
        "running",
        TEST_START_MS,
    ));
    assert_eq!(opt_handle, "@code-optimizer");

    // List agents tool exposes @code-optimizer
    let list_agents_tool = ListAgentsTool::new(ctx.mailbox_hub.clone());
    let list_res = list_agents_tool.execute_sync(&json!({}))?;
    let agents = list_res["agents"].as_array().expect("agents array");
    let opt_agent = agents
        .iter()
        .find(|a| a["handle"] == "@code-optimizer")
        .expect("agent found");
    assert_eq!(opt_agent["agent_id"], child_id);
    assert_eq!(opt_agent["state"], "running");

    // Send message by @<role> handle
    let send_tool =
        SendAgentMessageTool::new(ctx.mailbox_hub.clone()).with_sender_id(PARENT_RUN_ID);
    let send_res = send_tool.execute_sync(&json!({
        "to": "@code-optimizer",
        "message": "Please optimize the matrix multiply kernel in WGSL.",
        "steer_mode": "preempt_in_flight_turn",
    }))?;
    assert_eq!(send_res["delivered"], true);
    assert_eq!(send_res["resolved_agent_id"], child_id);

    // Child inbox received the message
    let drained = ctx
        .inbox
        .await_next_wakeup(child_id, "turn_1", TEST_START_MS)
        .await;
    assert_eq!(drained.len(), 1);
    match &drained[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            content,
            interrupt,
            ..
        } => {
            assert_eq!(sender_id, PARENT_RUN_ID);
            assert!(content.contains("matrix multiply kernel"));
            assert!(*interrupt);
        }
        other => {
            return Err(format!("expected PeerAgentMessage, got {other:?}").into());
        }
    }

    Ok(())
}

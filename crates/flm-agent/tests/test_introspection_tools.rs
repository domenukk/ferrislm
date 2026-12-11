// verification-level: V5
#![forbid(unsafe_code)]
//! In-depth integration tests for [`RuntimeStatusTool`] (`runtime_status`) and
//! [`TrajectorySearchTool`] (`trajectory_search`), verifying strongly-typed Rust structs/enums,
//! post-compaction self-trajectory recovery, cross-subagent trajectory search, `AgentMailboxHub`
//! wiring, `SubagentSupervisor` lifecycle transitions, secret redaction, per-scope `[tools]`
//! filtering, direct `llm_tool::RustTool` invocation, and embedded Monty Python orchestration.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AgentMailboxHub, Policy, Tool, ToolName, ToolOutputBudgetGuard, ToolRegistry,
    inbox::{AgentInbox, AsyncToolRuntime},
    log_ring::LogRingBuffer,
    subagent::{ReportToParentArgs, SubagentOutcomeStatus, SubagentSupervisor},
    tools::{
        ConversationHistoryIndex, InferenceBackendKind, ModelThroughputSnapshot, PythonTool,
        RuntimeIntrospectionHandle, RuntimeStatusArgs, RuntimeStatusResult, RuntimeStatusTool,
        SearchResultLimit, SubagentLifecycleStatus, SubagentModelTier, TOOL_NAME_PYTHON,
        TOOL_NAME_RUNTIME_STATUS, TOOL_NAME_TRAJECTORY_SEARCH, TrajectoryId, TrajectorySearchArgs,
        TrajectorySearchResult, TrajectorySearchScope, TrajectorySearchTool, TurnSpeakerRole,
    },
};
use flm_config::{ToolExecutionScope, ToolsConfig};
use llm_tool::{RustTool, ToolContext};
use serde_json::json;

#[test]
fn test_introspection_tools_registered_in_with_builtins_and_mailbox_hub_wired() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    assert!(
        registry
            .get(&ToolName::new(TOOL_NAME_RUNTIME_STATUS))
            .is_some(),
        "runtime_status must be registered in ToolRegistry::with_builtins"
    );
    assert!(
        registry
            .get(&ToolName::new(TOOL_NAME_TRAJECTORY_SEARCH))
            .is_some(),
        "trajectory_search must be registered in ToolRegistry::with_builtins"
    );

    // Verify the built-in RuntimeIntrospectionHandle is automatically wired to the registry's
    // AgentMailboxHub so subagent trajectories recorded on the hub are immediately searchable!
    let mailbox_hub = &registry.execution_context().mailbox_hub;
    mailbox_hub.record_turn(
        "sub_builtin_01",
        TurnSpeakerRole::Assistant,
        "qwen3-8b-q4_k_m",
        "Discovered kernel heap overflow in driver_ioctl_parse() (CVE-2026-9901).",
    );
    mailbox_hub.record_turn(
        "sub_builtin_02",
        TurnSpeakerRole::Tool,
        "qwen3-8b-q4_k_m",
        "Symbolicated crash at 0xffff800010203040 in usb_audio_urb_complete.",
    );

    let search_tool = registry
        .get(&ToolName::new(TOOL_NAME_TRAJECTORY_SEARCH))
        .expect("trajectory_search registered");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let hit1 = rt
        .block_on(search_tool.execute(&json!({
            "query": "CVE-2026-9901",
            "scope": "subagents"
        })))
        .expect("search sub_builtin_01");
    let resp1: TrajectorySearchResult =
        serde_json::from_value(hit1).expect("typed TrajectorySearchResult");
    assert_eq!(resp1.count, 1);
    assert_eq!(
        resp1.results[0].trajectory_id,
        TrajectoryId::new("sub_builtin_01")
    );
    assert_eq!(resp1.results[0].role, TurnSpeakerRole::Assistant);

    let hit2 = rt
        .block_on(search_tool.execute(&json!({
            "query": "usb_audio_urb_complete",
            "scope": "subagents"
        })))
        .expect("search sub_builtin_02");
    let resp2: TrajectorySearchResult =
        serde_json::from_value(hit2).expect("typed TrajectorySearchResult");
    assert_eq!(resp2.count, 1);
    assert_eq!(
        resp2.results[0].trajectory_id,
        TrajectoryId::new("sub_builtin_02")
    );
    assert_eq!(resp2.results[0].role, TurnSpeakerRole::Tool);

    // Also verify RuntimeStatusTool::handle.self_index on the registered tool:
    let status_tool_arc = registry
        .get(&ToolName::new(TOOL_NAME_RUNTIME_STATUS))
        .expect("runtime_status registered");
    let status_tool = status_tool_arc
        .as_any()
        .and_then(|a| a.downcast_ref::<RuntimeStatusTool>())
        .expect("downcast RuntimeStatusTool");
    status_tool.handle().self_index().add_turn(
        TurnSpeakerRole::User,
        "Pinpoint root cause in usb_audio_urb_complete.",
    );
    let status_val = rt
        .block_on(status_tool_arc.execute(&json!({})))
        .expect("runtime_status");
    let status: RuntimeStatusResult =
        serde_json::from_value(status_val).expect("typed RuntimeStatusResult");
    assert_eq!(status.total_self_turns, 1);
    assert!(status.registered_trajectory_ids.len() >= 3);
}

#[tokio::test]
async fn test_post_compaction_self_trajectory_recovery_and_cross_subagent_search() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    // Early turns (before context compaction):
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Audit the database listener on port 9443 with fingerprint SHA256-9f86d081884c7d659a2feaa0c55ad015.",
    );
    self_index.add_turn(
        TurnSpeakerRole::Tool,
        "shell output: listener_pid=48192 TLS_CIPHER=TLS_AES_256_GCM_SHA384",
    );
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Verified listener PID 48192 on port 9443 using TLS_AES_256_GCM_SHA384.",
    );

    let supervisor = SubagentSupervisor::new();
    let (_cancel_1, _prompt_1) = supervisor.spawn_subagent_run_with_ring(
        "sub_0001",
        "main_run",
        "Auth Auditor",
        SubagentModelTier::Compact.as_str(),
        1_700_000_000_000,
        Arc::new(LogRingBuffer::new()),
    );

    let sub_index_1 = ConversationHistoryIndex::with_trajectory_id("sub_0001");
    sub_index_1.add_turn(
        TurnSpeakerRole::Assistant,
        "Discovered token validation bypass in oauth2_verify_jwt() at src/auth.rs:142 (finding ID: AUTH-BUG-77).",
    );

    let sub_index_2 = ConversationHistoryIndex::with_trajectory_id("sub_0002");
    sub_index_2.add_turn_full(
        TurnSpeakerRole::Tool,
        "Fetched external advisory: CVE-2026-4242 affects parser < 2.4.1",
        false,
        true, // tainted by untrusted web fetch
    );

    let handle = RuntimeIntrospectionHandle::new(self_index.clone())
        .with_supervisor(supervisor)
        .with_async_runtime(AsyncToolRuntime::new(AgentInbox::default()));
    handle.register_trajectory("sub_0001", sub_index_1);
    handle.register_trajectory("sub_0002", sub_index_2);

    handle.update_metrics(ModelThroughputSnapshot {
        model_id: "qwen3-8b-q4_k_m".to_owned(),
        backend_kind: InferenceBackendKind::VkCompute,
        decode_tok_per_sec: 78.4,
        prefill_tok_per_sec: 640.0,
        ttft_ms: 38,
        kv_cache_hit_rate_pct: 92.5,
        context_used_tokens: 28_000,
        context_limit_tokens: 32_768,
        compaction_count: 0,
    });

    // Simulate context compaction evicting turns 0..=2 from the active prompt window
    // down to 1,400 tokens of compacted summary, while preserving turns 0..=2 in the archive!
    handle.record_compaction_event(2, 1_400);

    // Add post-compaction turns 3 and 4:
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Now write the report including the exact SHA256 fingerprint and listener PID from earlier.",
    );
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Let me look up the pre-compaction turns via trajectory_search.",
    );

    let status_tool = RuntimeStatusTool::new(handle.clone());
    let search_tool = TrajectorySearchTool::new(handle);

    // 1. Verify runtime_status deserializes cleanly into strongly-typed RuntimeStatusResult
    let status_val = status_tool
        .execute_sync(&json!({}))
        .expect("runtime_status should succeed");
    let status: RuntimeStatusResult =
        serde_json::from_value(status_val).expect("typed RuntimeStatusResult");
    assert_eq!(status.model.model_id, "qwen3-8b-q4_k_m");
    assert_eq!(status.model.backend_kind, InferenceBackendKind::VkCompute);
    assert_eq!(status.model.compaction_count, 1);
    assert_eq!(status.model.context_used_tokens, 1_400);
    assert_eq!(status.total_self_turns, 5);
    assert_eq!(status.archived_pre_compaction_turns, 3);
    assert_eq!(status.running_subagent_count, 1);
    assert_eq!(
        status.running_agents[0].subagent_id,
        TrajectoryId::new("sub_0001")
    );
    assert_eq!(status.running_agents[0].role, "Auth Auditor");
    assert_eq!(
        status.running_agents[0].model_tier,
        SubagentModelTier::Compact
    );
    assert_eq!(
        status.running_agents[0].status,
        SubagentLifecycleStatus::Running
    );

    // 2. Recover exact pre-compaction detail (`scope = "compacted"`)
    let compacted_val = search_tool
        .execute_sync(&json!({
            "query": "SHA256-9f86d081884c7d659a2feaa0c55ad015",
            "scope": "compacted"
        }))
        .expect("compacted trajectory_search should succeed");
    let compacted_hit: TrajectorySearchResult =
        serde_json::from_value(compacted_val).expect("typed TrajectorySearchResult");
    assert_eq!(compacted_hit.count, 1);
    assert_eq!(
        compacted_hit.results[0].trajectory_id,
        TrajectoryId::self_trajectory()
    );
    assert_eq!(compacted_hit.results[0].turn_index, 0);
    assert_eq!(compacted_hit.results[0].role, TurnSpeakerRole::User);
    assert!(compacted_hit.results[0].compacted);

    // 3. Search across subagent trajectories (`scope = "subagents"`)
    let subagent_val = search_tool
        .execute_sync(&json!({
            "query": "AUTH-BUG-77",
            "scope": "subagents"
        }))
        .expect("subagents trajectory_search should succeed");
    let subagent_hit: TrajectorySearchResult =
        serde_json::from_value(subagent_val).expect("typed TrajectorySearchResult");
    assert_eq!(subagent_hit.count, 1);
    assert_eq!(
        subagent_hit.results[0].trajectory_id,
        TrajectoryId::new("sub_0001")
    );
    assert!(
        subagent_hit.results[0]
            .content
            .contains("oauth2_verify_jwt()")
    );

    // 4. Verify cross-trajectory taint visibility (`tainted: true` on `sub_0002`)
    let tainted_val = search_tool
        .execute_sync(&json!({
            "query": "CVE-2026-4242",
            "trajectory_id": "sub_0002"
        }))
        .expect("explicit trajectory_id search should succeed");
    let tainted_hit: TrajectorySearchResult =
        serde_json::from_value(tainted_val).expect("typed TrajectorySearchResult");
    assert_eq!(tainted_hit.count, 1);
    assert!(tainted_hit.results[0].tainted);
}

#[test]
fn test_multi_stage_compaction_timeline_and_active_vs_compacted_filtering() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    // Wave 1 turns (indices 0, 1):
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Wave1: Target binary hash is BLAKE3-aa11bb22cc33 and base address is 0x401000.",
    );
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Wave1: Disassembled entrypoint at 0x401000 for BLAKE3-aa11bb22cc33.",
    );

    let handle = RuntimeIntrospectionHandle::new(self_index.clone());
    // First compaction compacts turns 0..=1
    handle.record_compaction_event(1, 800);

    // Wave 2 turns (indices 2, 3):
    self_index.add_turn(
        TurnSpeakerRole::Tool,
        "Wave2: Found gadget at 0x402340 (pop rdi; ret) in BLAKE3-aa11bb22cc33.",
    );
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Wave2: Recorded ROP gadget at 0x402340.",
    );

    // Before second compaction, searching `scope = "compacted"` for `BLAKE3-aa11bb22cc33`
    // must only return turns 0 and 1 (not turn 2 which is still in the active window).
    let search_tool = TrajectorySearchTool::new(handle.clone());
    let wave1_compacted: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "BLAKE3-aa11bb22cc33",
                "scope": "compacted"
            }))
            .expect("wave1 compacted search"),
    )
    .expect("typed response");
    assert_eq!(wave1_compacted.count, 2);
    assert!(wave1_compacted.results.iter().all(|r| r.turn_index <= 1));

    // Second compaction compacts up through turn 3:
    handle.record_compaction_event(3, 1_100);

    // Wave 3 turn (index 4, active window):
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Wave3: Combine the base address and ROP gadget for BLAKE3-aa11bb22cc33.",
    );

    let status_tool = RuntimeStatusTool::new(handle);
    let status: RuntimeStatusResult = serde_json::from_value(
        status_tool
            .execute_sync(&json!({}))
            .expect("runtime_status"),
    )
    .expect("typed RuntimeStatusResult");
    assert_eq!(status.model.compaction_count, 2);
    assert_eq!(status.total_self_turns, 5);
    assert_eq!(status.archived_pre_compaction_turns, 4);

    // Now `scope = "compacted"` returns turns 0, 1, and 2 (all pre-compaction turns matching query),
    // while excluding turn 4 (which is still active):
    let wave2_compacted: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "BLAKE3-aa11bb22cc33",
                "scope": "compacted"
            }))
            .expect("wave2 compacted search"),
    )
    .expect("typed response");
    assert_eq!(wave2_compacted.count, 3);
    assert!(
        wave2_compacted
            .results
            .iter()
            .all(|r| r.compacted && r.turn_index < 4)
    );

    // And `scope = "self"` returns all 4 matching turns (both compacted and active):
    let all_self: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "BLAKE3-aa11bb22cc33",
                "scope": "self"
            }))
            .expect("all self search"),
    )
    .expect("typed response");
    assert_eq!(all_self.count, 4);
}

#[test]
fn test_subagent_lifecycle_transitions_and_background_task_telemetry() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    let supervisor = SubagentSupervisor::new();

    // Spawn 3 subagents:
    let (_cancel_a, _prompt_a) = supervisor.spawn_subagent_run_with_ring(
        "sub_alpha",
        "root_run",
        "Fuzzer Worker",
        SubagentModelTier::Compact.as_str(),
        1_700_000_010_000,
        Arc::new(LogRingBuffer::new()),
    );
    let (_cancel_b, _prompt_b) = supervisor.spawn_subagent_run_with_ring(
        "sub_beta",
        "root_run",
        "Patch Verifier",
        SubagentModelTier::Reasoning.as_str(),
        1_700_000_020_000,
        Arc::new(LogRingBuffer::new()),
    );
    let (_cancel_c, _prompt_c) = supervisor.spawn_subagent_run_with_ring(
        "sub_gamma",
        "root_run",
        "Corpus Minimizer",
        SubagentModelTier::Compact.as_str(),
        1_700_000_030_000,
        Arc::new(LogRingBuffer::new()),
    );

    supervisor.record_step("sub_alpha", 2, Some("python".to_owned()));
    supervisor.record_step("sub_beta", 1, Some("read_file".to_owned()));

    let async_rt = AsyncToolRuntime::new(AgentInbox::default());
    let (bg_task_id, _bg_sub_id) =
        async_rt.register_subagent_task("root_run", "cargo-fuzz-campaign", "compact", 16, 1_000);

    let handle = RuntimeIntrospectionHandle::new(self_index)
        .with_supervisor(supervisor.clone())
        .with_async_runtime(async_rt.clone());
    let status_tool = RuntimeStatusTool::new(handle);

    // Initially all 3 subagents are Running and 1 background task is active:
    let s1: RuntimeStatusResult =
        serde_json::from_value(status_tool.execute_sync(&json!({})).expect("status 1"))
            .expect("typed status 1");
    assert_eq!(s1.running_subagent_count, 3);
    assert_eq!(s1.completed_subagent_count, 0);
    assert_eq!(s1.active_background_task_count, 1);

    let alpha = s1
        .running_agents
        .iter()
        .find(|a| a.subagent_id == TrajectoryId::new("sub_alpha"))
        .expect("sub_alpha present");
    assert_eq!(alpha.steps_completed, 2);
    assert_eq!(alpha.last_tool_called, Some(ToolName::new("python")));
    assert_eq!(alpha.status, SubagentLifecycleStatus::Running);

    // Complete sub_beta via report_to_parent, cancel sub_gamma via stop_run, and finish the background task:
    supervisor
        .record_report_to_parent(
            "sub_beta",
            ReportToParentArgs {
                status: SubagentOutcomeStatus::Completed,
                summary: "Patch verified cleanly.".to_owned(),
                key_findings: vec![],
                modified_files: vec![],
                artifacts: vec![],
            },
        )
        .expect("record_report_to_parent for sub_beta");
    let cancelled_events = supervisor.stop_run("sub_gamma");
    assert_eq!(cancelled_events.len(), 1);
    let completed_bg = async_rt.complete_task(bg_task_id.as_str(), "crashes=0", false, 250);
    assert!(completed_bg);

    let s2: RuntimeStatusResult =
        serde_json::from_value(status_tool.execute_sync(&json!({})).expect("status 2"))
            .expect("typed status 2");
    assert_eq!(
        s2.running_subagent_count, 1,
        "only sub_alpha should still be counted as running"
    );
    assert_eq!(
        s2.completed_subagent_count, 2,
        "sub_beta and sub_gamma should be counted as finished"
    );
    assert_eq!(
        s2.active_background_task_count, 0,
        "completed background task must be removed from active_background_task_count"
    );

    let beta = s2
        .running_agents
        .iter()
        .find(|a| a.subagent_id == TrajectoryId::new("sub_beta"))
        .expect("sub_beta present");
    assert_eq!(beta.status, SubagentLifecycleStatus::Completed);
    assert_eq!(beta.model_tier, SubagentModelTier::Reasoning);

    let gamma = s2
        .running_agents
        .iter()
        .find(|a| a.subagent_id == TrajectoryId::new("sub_gamma"))
        .expect("sub_gamma present");
    assert_eq!(gamma.status, SubagentLifecycleStatus::CancelledByUser);
}

#[test]
fn test_role_filtering_limit_clamping_and_secret_redaction_in_trajectory_search() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    // Add a turn containing a master key secret:
    self_index.add_turn(
        TurnSpeakerRole::Tool,
        "env dump: FLM_MASTER_KEY=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef target_port=8443",
    );
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Check target_port=8443 configuration.",
    );
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Verified target_port=8443 is bound to localhost.",
    );

    let handle = RuntimeIntrospectionHandle::new(self_index);
    let search_tool = TrajectorySearchTool::new(handle);

    // 1. Verify FLM_MASTER_KEY is automatically redacted in stored & searched turns!
    let secret_check: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "target_port=8443",
                "role": "tool"
            }))
            .expect("tool role search"),
    )
    .expect("typed response");
    assert_eq!(secret_check.count, 1);
    assert_eq!(secret_check.results[0].role, TurnSpeakerRole::Tool);
    assert!(
        secret_check.results[0]
            .content
            .contains("FLM_MASTER_KEY=[REDACTED]"),
        "FLM_MASTER_KEY must be redacted in trajectory archive: {}",
        secret_check.results[0].content
    );
    assert!(
        !secret_check.results[0]
            .content
            .contains("0123456789abcdef0123456789abcdef"),
        "raw FLM_MASTER_KEY value must never appear in trajectory search results"
    );

    // 2. Verify filtering by `TurnSpeakerRole::User` only returns the user turn:
    let user_only: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "target_port=8443",
                "role": "user"
            }))
            .expect("user role search"),
    )
    .expect("typed response");
    assert_eq!(user_only.count, 1);
    assert_eq!(user_only.results[0].role, TurnSpeakerRole::User);

    // 3. Verify `SearchResultLimit` clamps limit=1 properly:
    let limited: TrajectorySearchResult = serde_json::from_value(
        search_tool
            .execute_sync(&json!({
                "query": "target_port=8443",
                "limit": 1
            }))
            .expect("limit=1 search"),
    )
    .expect("typed response");
    assert_eq!(limited.count, 1);
}

#[tokio::test]
async fn test_direct_llm_tool_trait_invocation_and_per_scope_tool_filtering() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    self_index.add_turn(
        TurnSpeakerRole::Assistant,
        "Recorded heap canary offset 0x1337c0de in session archive.",
    );
    let handle = RuntimeIntrospectionHandle::new(self_index);
    let status_tool = RuntimeStatusTool::new(handle.clone());
    let search_tool = TrajectorySearchTool::new(handle);

    let ctx = ToolContext::default();
    // Direct strongly-typed RustTool::call execution:
    let status_out = RustTool::call(&status_tool, RuntimeStatusArgs::default(), &ctx)
        .await
        .expect("RustTool::call status");
    let status_resp: RuntimeStatusResult =
        serde_json::from_str(status_out.content()).expect("deserialize RuntimeStatusResult");
    assert_eq!(status_resp.total_self_turns, 1);

    let search_out = RustTool::call(
        &search_tool,
        TrajectorySearchArgs {
            query: "0x1337c0de".to_owned(),
            scope: TrajectorySearchScope::SelfTrajectory,
            trajectory_id: None,
            role: Some(TurnSpeakerRole::Assistant),
            limit: Some(SearchResultLimit::new(5)),
        },
        &ctx,
    )
    .await
    .expect("RustTool::call search");
    let search_resp: TrajectorySearchResult =
        serde_json::from_str(search_out.content()).expect("deserialize TrajectorySearchResult");
    assert_eq!(search_resp.count, 1);
    assert_eq!(search_resp.results[0].role, TurnSpeakerRole::Assistant);

    // Verify per-scope [tools] filtering allows independent control over MainAgent vs Python visibility:
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let mut tools_cfg = ToolsConfig::default();
    tools_cfg
        .denied_tools
        .push(TOOL_NAME_TRAJECTORY_SEARCH.to_owned());
    tools_cfg
        .python_enabled_tools
        .insert(TOOL_NAME_TRAJECTORY_SEARCH.to_owned(), true);
    registry.set_tools_config(tools_cfg);

    assert!(
        !registry
            .is_tool_enabled_for_scope(TOOL_NAME_TRAJECTORY_SEARCH, ToolExecutionScope::MainAgent),
        "denied_tools must disable trajectory_search for ToolExecutionScope::MainAgent"
    );
    assert!(
        registry.is_tool_enabled_for_scope(TOOL_NAME_TRAJECTORY_SEARCH, ToolExecutionScope::Python),
        "python_enabled_tools must keep trajectory_search enabled for ToolExecutionScope::Python"
    );
}

#[tokio::test]
async fn test_python_adaptive_orchestration_with_runtime_status_and_trajectory_search() {
    let self_index = ConversationHistoryIndex::with_trajectory_id(TrajectoryId::self_trajectory());
    self_index.add_turn(
        TurnSpeakerRole::User,
        "Pre-compaction note: primary encryption key slot is SLOT_7_HSM.",
    );
    let supervisor = SubagentSupervisor::new();
    let (_cancel, _prompt) = supervisor.spawn_subagent_run_with_ring(
        "sub_worker_9",
        "main_run",
        "Crypto Scanner",
        SubagentModelTier::Compact.as_str(),
        1_700_000_050_000,
        Arc::new(LogRingBuffer::new()),
    );

    let mailbox_hub = AgentMailboxHub::new(ToolOutputBudgetGuard::default());
    mailbox_hub.record_turn(
        "sub_worker_9",
        TurnSpeakerRole::Assistant,
        "qwen3-8b-q4_k_m",
        "Confirmed HSM slot SLOT_7_HSM uses curve Ed25519.",
    );

    let handle = RuntimeIntrospectionHandle::new(self_index)
        .with_supervisor(supervisor)
        .with_mailbox_hub(mailbox_hub);
    handle.update_metrics(ModelThroughputSnapshot {
        model_id: "qwen3-8b-q4_k_m".to_owned(),
        backend_kind: InferenceBackendKind::VkCompute,
        decode_tok_per_sec: 82.0,
        prefill_tok_per_sec: 710.0,
        ttft_ms: 32,
        kv_cache_hit_rate_pct: 95.0,
        context_used_tokens: 1_200,
        context_limit_tokens: 32_768,
        compaction_count: 0,
    });
    handle.record_compaction_event(0, 950);

    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    registry
        .register_or_replace_llm_tool(RuntimeStatusTool::new(handle.clone()))
        .expect("register runtime_status");
    registry
        .register_or_replace_llm_tool(TrajectorySearchTool::new(handle))
        .expect("register trajectory_search");

    let py_tool = registry
        .get(&ToolName::new(TOOL_NAME_PYTHON))
        .expect("python tool registered")
        .as_any()
        .and_then(|a| a.downcast_ref::<PythonTool>())
        .expect("downcast PythonTool")
        .clone();

    let script = r#"
status = tools.runtime_status()
compacted = tools.trajectory_search(query="SLOT_7_HSM", scope="compacted")
sub = tools.trajectory_search(query="SLOT_7_HSM", scope="subagents")
can_spawn_more = status["running_subagent_count"] < 4 and status["model"]["decode_tok_per_sec"] > 50.0
print(f"BACKEND={status['model']['backend_kind']} CAN_SPAWN={can_spawn_more}")
print(f"SELF_COMPACTED={compacted['results'][0]['role']}:{compacted['results'][0]['compacted']}")
print(f"SUB_MATCH={sub['results'][0]['trajectory_id']}:{sub['results'][0]['content']}")
"#;
    let py_out = py_tool
        .execute(&json!({ "code": script }))
        .await
        .expect("python adaptive orchestration script should succeed");
    let stdout = py_out["stdout"].as_str().unwrap_or("");
    assert!(
        stdout.contains("BACKEND=vk-compute CAN_SPAWN=True"),
        "unexpected python stdout: {stdout}"
    );
    assert!(
        stdout.contains("SELF_COMPACTED=user:True"),
        "unexpected python stdout: {stdout}"
    );
    assert!(
        stdout.contains("SUB_MATCH=sub_worker_9:Confirmed HSM slot SLOT_7_HSM uses curve Ed25519."),
        "unexpected python stdout: {stdout}"
    );
}

#[test]
fn test_background_service_reasoning_subagent_preserves_tier_and_resolved_model_id() {
    use flm_agent::{RamBudgetClass, subagent::ResolvedModelId};

    let requested_tier = SubagentModelTier::Reasoning;
    let resolved_id: ResolvedModelId = requested_tier
        .route_for_ram_budget(Some(RamBudgetClass::BackgroundService))
        .expect("Reasoning under BackgroundService should downgrade to remote:reasoning");
    assert_eq!(resolved_id.as_str(), "remote:reasoning");

    let supervisor = SubagentSupervisor::new();
    let ring = Arc::new(LogRingBuffer::new());
    let (_cancel, _prompt) = supervisor.spawn_subagent_run_with_ring(
        "sub_bg_reasoning",
        "parent_bg",
        "BackgroundReasoningAuditor",
        resolved_id,
        1_000,
        ring,
    );

    let handle = RuntimeIntrospectionHandle::new(ConversationHistoryIndex::new())
        .with_supervisor(supervisor);
    let status_tool = RuntimeStatusTool::new(handle);
    let status_val = status_tool
        .execute_sync(&json!({}))
        .expect("runtime_status should succeed");
    let status: RuntimeStatusResult =
        serde_json::from_value(status_val).expect("typed RuntimeStatusResult");
    assert_eq!(status.running_agents.len(), 1);
    let summary = &status.running_agents[0];
    assert_eq!(
        summary.model_tier,
        SubagentModelTier::Reasoning,
        "RunningAgentSummary.model_tier must preserve the requested Reasoning tier instead of collapsing to Custom(\"remote:reasoning\")"
    );
    assert_eq!(
        summary.resolved_model_id,
        ResolvedModelId::new("remote:reasoning"),
        "RunningAgentSummary.resolved_model_id must report the routed remote:reasoning descriptor"
    );
}

#[test]
fn test_user_steer_envelope_distinguishes_all_three_steer_modes() {
    use flm_agent::prompts::{SteerMode, parse_steer_mode, render_user_steer_envelope};

    let env_interrupt = render_user_steer_envelope(SteerMode::Interrupt, "stop now");
    let env_after_tool = render_user_steer_envelope(SteerMode::AfterCurrentTool, "focus on tests");
    let env_next_turn = render_user_steer_envelope(SteerMode::NextTurn, "run clippy next");

    assert_ne!(
        env_after_tool, env_next_turn,
        "SteerMode::AfterCurrentTool and SteerMode::NextTurn must render distinct <user_steer> envelopes"
    );
    assert_ne!(env_interrupt, env_after_tool);
    assert_ne!(env_interrupt, env_next_turn);
    assert!(env_interrupt.contains("[mode=interrupt]"));
    assert!(env_after_tool.contains("[mode=aftercurrenttool]"));
    assert!(env_next_turn.contains("[mode=nextturn]"));
    assert!(
        parse_steer_mode("unrecognized_mode").is_err(),
        "Generated FromStr must reject unmapped SteerMode variants"
    );
}

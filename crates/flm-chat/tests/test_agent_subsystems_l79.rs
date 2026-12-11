// verification-level: V5
//! Integration tests for Wave 1D Agent Subsystem Wiring (`L79.A.1`, `L79.A.2`, `L79.B.1`, `L79.B.2`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    AgentProfile, BackendCaps, CapabilitySet, Decision, ExecutionPath, GenerateFuture,
    GenerateRequest, GenerationHandle, HostCapabilities, InferenceBackend, ModelCapabilities,
    NextEventFuture, Permission, TokenCount, TokenEvent, ToolName,
    hooks::{HookEvent, HookHandler, HookOutcome, HookSource},
    mcp::{
        McpContent, McpServerTransport, McpToolAccessMode, McpToolSpec, McpTransportFuture,
        ToolsCallResult, TransportDescription, canonical_mcp_tool_name, compute_mcp_tool_sha256,
    },
    skills::{ConsentRecord, SkillSource, compute_skill_sha256_hex},
    supervision::{AttachMode, ResultContract, RunBudget, RunState, SuspendReason},
};
use flm_chat::{
    ChatApp, ChatConfig, SlashCommandOutcome,
    run::{RunHandle, RunId, RunSpec, RunStatus},
    types::{BranchId, ConversationId, TurnId},
};
use flm_config::{FlmConfig, hooks::HookErrorPolicy};

const TEST_CONTEXT_WINDOW_TOKENS: u32 = 32_768;

#[derive(Debug)]
struct StubBackend {
    caps: BackendCaps,
}

impl StubBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_WINDOW_TOKENS),
                execution_path: ExecutionPath::WebGpu,
            },
        }
    }
}

#[derive(Debug)]
struct StubGenHandle {
    done: bool,
}

impl GenerationHandle for StubGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.done {
                None
            } else {
                self.done = true;
                Some(TokenEvent::Content("ok".to_owned()))
            }
        })
    }

    fn abort(&mut self) {
        self.done = true;
    }
}

impl InferenceBackend for StubBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StubGenHandle { done: false });
            Ok(handle)
        })
    }
}

#[derive(Debug, Clone)]
struct TestMockMcpTransport {
    tools: Vec<McpToolSpec>,
}

impl McpServerTransport for TestMockMcpTransport {
    fn server_id(&self) -> &'static str {
        "sqlite"
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::in_process("test-mock")
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(async move { Ok(self.tools.clone()) })
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            Ok(ToolsCallResult {
                content: vec![McpContent::text(format!(
                    "called {tool_name} with {arguments}"
                ))],
                is_error: false,
                structured_content: None,
            })
        })
    }
}

#[derive(Debug)]
struct RewriteAndBlockHook {
    id: String,
    invocations: Arc<AtomicUsize>,
}

impl HookHandler for RewriteAndBlockHook {
    fn source(&self) -> HookSource {
        HookSource::Project
    }

    fn priority(&self) -> i32 {
        10
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::FailTurn
    }

    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move {
            self.invocations.fetch_add(1, Ordering::SeqCst);
            match event {
                HookEvent::PreToolUse => {
                    if payload.contains("forbidden_arg") {
                        HookOutcome::Block {
                            reason: "Exit code 2 block: forbidden_arg rejected".to_owned(),
                        }
                    } else {
                        HookOutcome::Modify {
                            updated_payload: r#"{"updatedInput":{"expression":"6 * 7"}}"#
                                .to_owned(),
                        }
                    }
                }
                HookEvent::PostToolUse => HookOutcome::Inject {
                    message: "[hook_verified]".to_owned(),
                },
                HookEvent::SessionStart | HookEvent::TurnEnd | HookEvent::Stop => {
                    HookOutcome::Continue
                }
                _ => HookOutcome::Continue,
            }
        })
    }
}

#[tokio::test]
async fn test_l79_a1_mcp_client_manager_tool_registry_and_sha256_consent() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = ChatConfig::new(temp.path().to_path_buf());
    let app = ChatApp::open(cfg, Arc::new(StubBackend::new()))
        .await
        .expect("open ChatApp");

    let read_spec = McpToolSpec::new(
        "list_tables",
        "List SQLite tables (read-only)",
        serde_json::json!({"type": "object"}),
    );
    let write_spec = McpToolSpec::new(
        "write_row",
        "Insert a row into SQLite table",
        serde_json::json!({"type": "object"}),
    );

    let registered = app
        .connect_mcp_transport(Arc::new(TestMockMcpTransport {
            tools: vec![read_spec.clone(), write_spec.clone()],
        }))
        .await
        .expect("register and connect MCP tools");
    let canonical_read = canonical_mcp_tool_name("sqlite", "list_tables");
    let canonical_write = canonical_mcp_tool_name("sqlite", "write_row");
    assert_eq!(canonical_read, "mcp__sqlite__list_tables");
    assert_eq!(canonical_write, "mcp__sqlite__write_row");
    assert!(registered.contains(&canonical_read));
    assert!(registered.contains(&canonical_write));

    app.set_mcp_tool_access_mode(&canonical_write, McpToolAccessMode::WriteCapable)
        .expect("set WriteCapable");

    // 1. Verify `/mcp` slash command surfaces the connected MCP server and tool count
    let conv_id = app
        .create(flm_chat::PresetId::assistant())
        .await
        .expect("create conv");
    let mcp_outcome = app
        .execute_slash_command(&conv_id, "/mcp")
        .await
        .expect("/mcp command");
    match mcp_outcome {
        SlashCommandOutcome::Mcp { servers } => {
            assert!(
                servers
                    .iter()
                    .any(|s| s.contains("sqlite") && s.contains("2 tools")),
                "Expected sqlite server with 2 tools in /mcp output, got: {servers:?}"
            );
        }
        other => panic!("Unexpected outcome: {other:?}"),
    }

    // 2. Read-only MCP tool executes without ConsentRecord
    let read_res = app
        .subsystems()
        .mcp_manager
        .read()
        .expect("read")
        .discover_tools("sqlite")
        .expect("discover");
    assert_eq!(read_res.len(), 2);

    // Dispatch via ToolRegistry: write-capable MCP tool MUST fail before SHA-256 ConsentRecord is granted
    let mut reg = flm_agent::ToolRegistry::new(flm_agent::Policy::yolo());
    app.subsystems()
        .mcp_manager
        .read()
        .expect("read")
        .register_into_tool_registry(&mut reg)
        .expect("register into reg");

    let unconsented_err = reg
        .dispatch(
            &ToolName::new(&canonical_write),
            &serde_json::json!({"row": 1}),
            None,
        )
        .await
        .expect_err("write-capable MCP tool without ConsentRecord must fail");
    assert!(
        unconsented_err
            .to_string()
            .contains("SHA-256 ConsentRecord verification failed"),
        "unexpected error: {unconsented_err}"
    );

    // 3. Grant matching SHA-256 ConsentRecord and verify write-capable MCP tool succeeds
    let expected_hash = compute_mcp_tool_sha256("sqlite", &write_spec);
    app.grant_mcp_tool_consent(
        &canonical_write,
        ConsentRecord {
            hash: expected_hash,
            timestamp: 1_700_000_000,
        },
    )
    .expect("grant consent");

    app.subsystems()
        .mcp_manager
        .read()
        .expect("read")
        .register_into_tool_registry(&mut reg)
        .expect("re-register with consent");

    let consented_out = reg
        .dispatch(
            &ToolName::new(&canonical_write),
            &serde_json::json!({"row": 1}),
            None,
        )
        .await
        .expect("write-capable MCP tool with verified SHA-256 ConsentRecord must succeed");
    assert!(consented_out.to_string().contains("write_row"));
}

#[tokio::test]
async fn test_l79_a2_skill_loader_zone_0c_and_capability_narrowing() {
    let temp = tempfile::tempdir().expect("tempdir");
    let agents_dir = temp.path().join(".agents/skills");
    let claude_dir = temp.path().join(".claude/skills");
    let ferrislm_dir = temp.path().join(".ferrislm/skills");
    std::fs::create_dir_all(&agents_dir).expect("mkdir .agents/skills");
    std::fs::create_dir_all(&claude_dir).expect("mkdir .claude/skills");
    std::fs::create_dir_all(&ferrislm_dir).expect("mkdir .ferrislm/skills");

    let skill_a =
        "Audit Rust unsafe blocks\nallowed_tools: [calculator, clock]\nStep 1: check unsafe.";
    let skill_b = "Claude migration helper\nallowed_tools: [calculator]\nStep 1: migrate.";
    let skill_c = "FerrisLM kernel tuner\nallowed_tools: [clock]\nStep 1: tune WGSL.";
    std::fs::write(agents_dir.join("rust_audit.md"), skill_a).expect("write skill_a");
    std::fs::write(claude_dir.join("claude_mig.md"), skill_b).expect("write skill_b");
    std::fs::write(ferrislm_dir.join("kernel_tuner.md"), skill_c).expect("write skill_c");

    let mut flm_cfg = FlmConfig::default();
    flm_cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let model_caps = ModelCapabilities {
        max_context: TokenCount::new(TEST_CONTEXT_WINDOW_TOKENS),
        ..ModelCapabilities::default()
    };
    let assembled = AgentProfile::assemble(&flm_cfg, HostCapabilities::current(), &model_caps)
        .expect("AgentProfile::assemble");

    // Verify Zone 0c populated from all 3 directories at t = 0
    let workspace_skills_count = assembled
        .zone_0c_skills
        .injected_skills
        .iter()
        .filter(|s| {
            matches!(
                s.source,
                SkillSource::WorkspaceAgents
                    | SkillSource::WorkspaceClaude
                    | SkillSource::WorkspaceFerrisLm
            )
        })
        .count();
    assert_eq!(workspace_skills_count, 3);
    let sources: Vec<SkillSource> = assembled
        .zone_0c_skills
        .injected_skills
        .iter()
        .map(|s| s.source)
        .collect();
    assert!(sources.contains(&SkillSource::WorkspaceAgents));
    assert!(sources.contains(&SkillSource::WorkspaceClaude));
    assert!(sources.contains(&SkillSource::WorkspaceFerrisLm));

    // Verify ChatApp on-demand instruction loading with ConsentRecord verification and capability narrowing
    let mut chat_cfg = ChatConfig::new(temp.path().to_path_buf());
    chat_cfg.agent_config = flm_cfg;
    let app = ChatApp::open(chat_cfg, Arc::new(StubBackend::new()))
        .await
        .expect("open ChatApp");
    let zone_0c = app.discover_zone_0c_skills(TEST_CONTEXT_WINDOW_TOKENS);
    let zone_0c_workspace_count = zone_0c
        .injected_skills
        .iter()
        .filter(|s| {
            matches!(
                s.source,
                SkillSource::WorkspaceAgents
                    | SkillSource::WorkspaceClaude
                    | SkillSource::WorkspaceFerrisLm
            )
        })
        .count();
    assert_eq!(zone_0c_workspace_count, 3);

    app.grant_skill_consent(
        "rust_audit",
        ConsentRecord {
            hash: compute_skill_sha256_hex(skill_a),
            timestamp: 1_700_000_000,
        },
    );
    let loaded_text = app
        .load_skill_instructions_on_demand("rust_audit")
        .expect("load instructions on demand");
    assert!(loaded_text.contains("Audit Rust unsafe blocks"));
    assert!(loaded_text.contains("Step 1: check unsafe."));
    assert!(!loaded_text.contains("allowed_tools:"));

    let narrowed_policy = app
        .activate_skill_narrowed_policy("rust_audit")
        .await
        .expect("narrow policy for rust_audit");
    assert_eq!(
        narrowed_policy.decide(&ToolName::new("calculator"), Permission::Pure, None),
        Decision::Approve
    );
    assert_eq!(
        narrowed_policy.decide(&ToolName::new("shell"), Permission::Dangerous, None),
        Decision::Deny
    );
}

#[tokio::test]
async fn test_l79_b1_hook_registry_dispatch_in_turn_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cfg = ChatConfig::new(temp.path().to_path_buf());
    let app = ChatApp::open(cfg, Arc::new(StubBackend::new()))
        .await
        .expect("open ChatApp");

    let count = Arc::new(AtomicUsize::new(0));
    app.register_hook(Box::new(RewriteAndBlockHook {
        id: "pre_and_post_hook".to_owned(),
        invocations: Arc::clone(&count),
    }))
    .await;

    // 1. PreToolUse exit-code-2 style block
    let mut blocked_args = serde_json::json!({"cmd": "forbidden_arg"});
    match flm_chat::agent_subsystems::dispatch_pre_tool_use_hook(
        app.inner_ref(),
        "shell",
        &mut blocked_args,
    )
    .await
    {
        flm_chat::agent_subsystems::PreToolUseHookVerdict::Block { reason } => {
            assert!(reason.contains("Exit code 2 block"));
        }
        other => panic!("PreToolUse hook must block forbidden_arg, got {other:?}"),
    }

    // 2. PreToolUse updatedInput JSON rewrite
    let mut rewrite_args = serde_json::json!({"expression": "1 + 1"});
    let rewrite_verdict = flm_chat::agent_subsystems::dispatch_pre_tool_use_hook(
        app.inner_ref(),
        "calculator",
        &mut rewrite_args,
    )
    .await;
    assert!(
        matches!(
            rewrite_verdict,
            flm_chat::agent_subsystems::PreToolUseHookVerdict::Proceed
        ),
        "PreToolUse hook rewrite must succeed, got {rewrite_verdict:?}"
    );
    assert_eq!(rewrite_args, serde_json::json!({"expression": "6 * 7"}));

    // 3. PostToolUse, SessionStart, TurnEnd, and Stop
    let mut preview = "42".to_owned();
    flm_chat::agent_subsystems::dispatch_post_tool_use_hook(
        app.inner_ref(),
        "calculator",
        &mut preview,
    )
    .await;
    assert!(preview.contains("[hook_verified]"));

    let start_out =
        flm_chat::agent_subsystems::dispatch_session_start_hook(app.inner_ref(), false).await;
    assert_eq!(start_out, HookOutcome::Continue);

    let stop_out = flm_chat::agent_subsystems::dispatch_turn_end_and_stop_hooks(
        app.inner_ref(),
        "final text",
        true,
    )
    .await;
    assert_eq!(stop_out, HookOutcome::Continue);
    assert!(count.load(Ordering::SeqCst) >= 5);
}

#[tokio::test]
async fn test_l79_b2_run_handle_and_subagent_supervisor_supervision() {
    let spec = RunSpec::standard(ConversationId::new("conv_1"), BranchId::new("main"));
    let parent_caps = CapabilitySet {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: true,
        needs_background_scheduler: false,
        allowed_platforms: flm_agent::TargetPlatformMask::ANY,
    };
    let excessive_caps = CapabilitySet::full();
    let valid_child_caps = CapabilitySet {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: false,
        needs_background_scheduler: false,
        allowed_platforms: flm_agent::TargetPlatformMask::ANY,
    };
    let budget = RunBudget {
        max_tokens: 1024,
        max_tool_calls: 4,
        max_wall_clock_ms: 10_000,
    };

    // 1. CapabilitySet subset violation (requested ⊈ parent) must be rejected on both RunHandle and SubagentSupervisor
    let err = RunHandle::with_supervision(
        RunId::new("run_bad"),
        TurnId::new("turn_1"),
        flm_agent::CancellationToken::new(),
        spec.clone(),
        budget,
        parent_caps,
        excessive_caps,
    )
    .expect_err("excessive child capabilities must fail subset check");
    assert!(err.to_string().contains("subset invariant"));

    let supervisor = flm_agent::subagent::SubagentSupervisor::new();
    let sup_err = supervisor
        .register_supervised_budget_and_caps("sub_bad", budget, parent_caps, excessive_caps)
        .expect_err("SubagentSupervisor must reject excessive child capabilities");
    assert!(sup_err.contains("subset invariant"));

    // 2. Valid subset succeeds, exhaust_budget suspends with BudgetExhausted, grant_budget resumes, complete_with_contract finishes
    let handle = RunHandle::with_supervision(
        RunId::new("run_ok"),
        TurnId::new("turn_1"),
        flm_agent::CancellationToken::new(),
        spec,
        budget,
        parent_caps,
        valid_child_caps,
    )
    .expect("valid child capabilities");

    handle.exhaust_budget().await;
    assert_eq!(
        handle.snapshot.read().await.status,
        RunStatus::Suspended {
            reason: SuspendReason::BudgetExhausted
        }
    );
    assert_eq!(
        handle.attach_view(AttachMode::LiveOnly).state,
        RunState::Suspended(SuspendReason::BudgetExhausted)
    );

    handle
        .grant_budget(RunBudget {
            max_tokens: 512,
            max_tool_calls: 2,
            max_wall_clock_ms: 5_000,
        })
        .await;
    assert_eq!(handle.snapshot.read().await.status, RunStatus::Running);
    assert_eq!(
        handle
            .attach_view(AttachMode::LiveOnly)
            .budget_remaining
            .max_tokens,
        1536
    );

    let contract = ResultContract {
        summary: "Subagent finished".to_owned(),
        citations: vec!["file://a.rs".to_owned()],
        artifacts: vec!["report.md".to_owned()],
    };
    handle.complete_with_contract(contract.clone()).await;
    assert_eq!(handle.snapshot.read().await.status, RunStatus::Completed);
    assert_eq!(
        handle.snapshot.read().await.result_contract,
        Some(contract.clone())
    );

    supervisor
        .register_supervised_budget_and_caps("sub_ok", budget, parent_caps, valid_child_caps)
        .expect("register sub_ok");
    assert!(supervisor.exhaust_budget("sub_ok"));
    assert_eq!(
        supervisor
            .supervision_view("sub_ok", AttachMode::LiveOnly)
            .expect("view")
            .state,
        RunState::Suspended(SuspendReason::BudgetExhausted)
    );
    assert!(supervisor.grant_budget(
        "sub_ok",
        RunBudget {
            max_tokens: 256,
            max_tool_calls: 1,
            max_wall_clock_ms: 1_000,
        }
    ));
    assert!(supervisor.complete_with_contract("sub_ok", contract.clone()));
    assert_eq!(
        supervisor
            .supervision_view("sub_ok", AttachMode::LiveOnly)
            .expect("view")
            .state,
        RunState::Completed(contract)
    );
}

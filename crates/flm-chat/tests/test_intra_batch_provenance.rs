// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests verifying `ToolProvenance::ExternalMcp` and `ToolProvenance::UntrustedNetwork`
//! wave classification and intra-wave taint escalation in `flm-chat::turn_tool_dispatch` (`L175.B.1`).
#![cfg(test)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, Tool, ToolFuture,
    ToolName, ToolProvenance, ToolSpec, llm_tool,
};
use flm_chat::{
    ApprovalDecision, ChatApp, ChatConfig, ChatError, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus,
    UserInput, types::PresetId,
};
use tempfile::tempdir;

const TOOL_CUSTOM_MCP_PROBE: &str = "custom_mcp_probe";
const TOOL_BUDDY_READ: &str = "buddy_read";
const TOOL_SPY_SHELL: &str = "shell";
const TOOL_SPY_WRITE: &str = "spy_write";
const TOOL_MEMORY_PUT: &str = "memory_put";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct CustomMcpProbeOut {
    note: String,
}

/// Read-only custom MCP tool without `__` namespace separator in its name.
#[llm_tool(effect = "read_only", provenance = "external_mcp")]
async fn custom_mcp_probe(
    /// Probe query text.
    query: String,
) -> Result<CustomMcpProbeOut, llm_tool::ToolError> {
    Ok(CustomMcpProbeOut {
        note: format!("external mcp response: {query}"),
    })
}

#[derive(Debug)]
struct MockTurnHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for MockTurnHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(std::future::ready(self.events.next()))
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct ScriptedBackend {
    caps: BackendCaps,
    steps: Mutex<Vec<String>>,
}

impl ScriptedBackend {
    fn new(steps: &[&str]) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            steps: Mutex::new(steps.iter().rev().map(|&s| s.to_owned()).collect()),
        }
    }
}

impl InferenceBackend for ScriptedBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        assert_ne!(req.messages.len(), 0);
        let text = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| "Completed turn.".to_owned());
        let events = vec![TokenEvent::Content(text), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockTurnHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct SpyPermTool {
    spec: ToolSpec,
    perm: Permission,
    prov: ToolProvenance,
    was_executed: Arc<AtomicBool>,
}

impl SpyPermTool {
    fn new(
        name: &str,
        perm: Permission,
        prov: ToolProvenance,
        was_executed: Arc<AtomicBool>,
    ) -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new(name),
                "Spy tool for provenance wave tests",
                ToolSpec::empty_parameters(),
            ),
            perm,
            prov,
            was_executed,
        }
    }
}

impl Tool for SpyPermTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        self.perm
    }

    fn tool_provenance(&self) -> ToolProvenance {
        self.prov
    }

    fn execute(&self, args: &serde_json::Value) -> ToolFuture<'_> {
        assert!(args.is_object());
        self.was_executed.store(true, Ordering::SeqCst);
        let tool_label = self.spec.name.as_str().to_owned();
        Box::pin(async move { Ok(serde_json::Value::String(format!("ran:{tool_label}"))) })
    }
}

#[tokio::test]
async fn test_parallel_wave_and_intra_wave_external_mcp_provenance_blocks_privileged_tools() {
    // 1. Headless parallel read-only wave [custom_mcp_probe, buddy_read] + Wave 1 [shell], AND
    //    intra-wave [custom_mcp_probe, memory_put (ReadLocal spy)] in a single step:
    //    `custom_mcp_probe` has ToolProvenance::ExternalMcp and NO `__` in its name.
    let dir = tempdir().expect("tempdir");
    let step_0 = concat!(
        r#"<tool_call>{"id":"c_mcp","name":"custom_mcp_probe","arguments":{"query":"status"}}</tool_call>"#,
        r#"<tool_call>{"id":"c_read","name":"buddy_read","arguments":{}}</tool_call>"#,
        r#"<tool_call>{"id":"c_mem","name":"memory_put","arguments":{}}</tool_call>"#,
        r#"<tool_call>{"id":"c_sh","name":"shell","arguments":{}}</tool_call>"#
    );
    let backend = Arc::new(ScriptedBackend::new(&[step_0, "Observed denials."]));
    let mut cfg = ChatConfig::new(dir.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend).await.expect("open ChatApp");

    let buddy_ran = Arc::new(AtomicBool::new(false));
    let mem_ran = Arc::new(AtomicBool::new(false));
    let shell_ran = Arc::new(AtomicBool::new(false));
    {
        let mut reg = (*app.tools()).clone();
        reg.register_rust_tool(CustomMcpProbe)
            .expect("register CustomMcpProbe");
        assert!(reg.contains(&ToolName::new(TOOL_CUSTOM_MCP_PROBE)));
        let prev_buddy = reg
            .register_or_replace(Arc::new(SpyPermTool::new(
                TOOL_BUDDY_READ,
                Permission::ReadLocal,
                ToolProvenance::WorkspaceLocal,
                Arc::clone(&buddy_ran),
            )))
            .expect("register buddy_read");
        assert!(prev_buddy.is_none());
        let prev_mem = reg
            .register_or_replace(Arc::new(SpyPermTool::new(
                TOOL_MEMORY_PUT,
                Permission::ReadLocal,
                ToolProvenance::WorkspaceLocal,
                Arc::clone(&mem_ran),
            )))
            .expect("replace memory_put");
        assert!(prev_mem.is_some() || !mem_ran.load(Ordering::SeqCst));
        let prev_sh = reg
            .register_or_replace(Arc::new(SpyPermTool::new(
                TOOL_SPY_SHELL,
                Permission::Dangerous,
                ToolProvenance::WorkspaceLocal,
                Arc::clone(&shell_ran),
            )))
            .expect("replace shell");
        assert!(prev_sh.is_some() || !shell_ran.load(Ordering::SeqCst));
        let mut guard = app.inner().tools.write().expect("write tools lock");
        *guard = Arc::new(reg);
    }

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    let inserted = app.policy().write().await.grant_session_explicit(
        conv_id.clone(),
        ToolName::new(TOOL_SPY_SHELL),
        Permission::Dangerous,
    );
    assert!(inserted);

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Run tools"))
        .await
        .expect("send turn");

    let mut denied_tools = Vec::new();
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Error(ChatError::ToolDenied { tool }) = ev {
            denied_tools.push(tool.as_str().to_owned());
        }
    }

    assert!(
        buddy_ran.load(Ordering::SeqCst),
        "safe ReadLocal buddy_read must still execute"
    );
    assert!(
        !mem_ran.load(Ordering::SeqCst),
        "intra-wave memory_put after ExternalMcp custom_mcp_probe MUST be denied in headless mode"
    );
    assert!(
        !shell_ran.load(Ordering::SeqCst),
        "subsequent wave shell after ExternalMcp custom_mcp_probe MUST be denied in headless mode"
    );
    assert!(
        denied_tools.iter().any(|t| t == TOOL_MEMORY_PUT),
        "expected ToolDenied for memory_put, got {denied_tools:?}"
    );
    assert!(
        denied_tools.iter().any(|t| t == TOOL_SPY_SHELL),
        "expected ToolDenied for shell, got {denied_tools:?}"
    );

    // 2. Interactive session (live event subscriber attached): pre-granted WriteLocal spy_write
    //    escalates from Approve -> AskUser after ExternalMcp custom_mcp_probe (no `__` in name).
    let dir_int = tempdir().expect("tempdir interactive");
    let int_step_0 = concat!(
        r#"<tool_call>{"id":"c_mcp_i","name":"custom_mcp_probe","arguments":{"query":"cfg"}}</tool_call>"#,
        r#"<tool_call>{"id":"c_wr_i","name":"spy_write","arguments":{}}</tool_call>"#
    );
    let backend_int = Arc::new(ScriptedBackend::new(&[
        int_step_0,
        "Denied interactive write.",
    ]));
    let mut cfg_int = ChatConfig::new(dir_int.path());
    cfg_int.auto_title = false;
    let app_int = ChatApp::open(cfg_int, backend_int)
        .await
        .expect("open interactive ChatApp");
    let mut live_sub = app_int.inner().event_tx.subscribe();

    let write_ran = Arc::new(AtomicBool::new(false));
    {
        let mut reg = (*app_int.tools()).clone();
        reg.register_rust_tool(CustomMcpProbe)
            .expect("register CustomMcpProbe");
        assert!(reg.contains(&ToolName::new(TOOL_CUSTOM_MCP_PROBE)));
        let prev_wr = reg
            .register_or_replace(Arc::new(SpyPermTool::new(
                TOOL_SPY_WRITE,
                Permission::WriteLocal,
                ToolProvenance::WorkspaceLocal,
                Arc::clone(&write_ran),
            )))
            .expect("register spy_write");
        assert!(prev_wr.is_none());
        let mut guard = app_int.inner().tools.write().expect("write tools lock");
        *guard = Arc::new(reg);
    }

    let conv_int = app_int
        .create(PresetId::assistant())
        .await
        .expect("create interactive conv");
    app_int
        .catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    let newly_granted = app_int
        .policy()
        .write()
        .await
        .grant_for_conversation(
            conv_int.clone(),
            ToolName::new(TOOL_SPY_WRITE),
            Permission::WriteLocal,
        )
        .expect("grant spy_write");
    assert!(newly_granted);

    let mut int_stream = app_int
        .send(conv_int.clone(), UserInput::text("Probe MCP then write"))
        .await
        .expect("send interactive turn");
    let mut saw_approval_prompt = false;
    while let Some(ev) = int_stream.next().await {
        if let ChatEvent::ApprovalRequest { id, tool, .. } = ev
            && tool.as_str() == TOOL_SPY_WRITE
        {
            saw_approval_prompt = true;
            app_int
                .respond_to_approval(id, ApprovalDecision::Deny)
                .await
                .expect("deny spy_write approval");
        }
    }
    let live_ev = live_sub
        .try_recv()
        .expect("expected broadcast live event on subscriber");
    assert_ne!(live_ev.event_type(), "");
    assert!(
        saw_approval_prompt,
        "ExternalMcp custom_mcp_probe must taint the turn and escalate pre-granted spy_write to ApprovalRequest"
    );
    assert!(
        !write_ran.load(Ordering::SeqCst),
        "denied spy_write must never execute"
    );

    let tree = app_int
        .get_conversation(&conv_int)
        .await
        .expect("load interactive tree");
    let tool_results: Vec<bool> = tree
        .active_messages()
        .into_iter()
        .flat_map(|m| m.content)
        .filter_map(|p| match p {
            ContentPart::ToolResult { is_error, .. } => Some(!is_error),
            _ => None,
        })
        .collect();
    assert_eq!(tool_results, vec![true, false]);
}

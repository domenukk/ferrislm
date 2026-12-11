// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L83.D.4`: Wire `TaintedHeadlessAutoApprover` into Production `flm-chat`
//! & `flm-cli` Approval Paths.
//!
//! Proves that an autonomous `ChatApp` turn that ingests `Provenance::Network` output from
//! `http_request` escalates `TaintedHeadlessAutoApprover` to `TurnTaint::UntrustedNetwork` and
//! rejects a subsequent `shell` call in the same turn without executing the shell subprocess.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Permission, TokenCount, TokenEvent, Tool, ToolFuture,
    ToolName, ToolSpec,
};
use flm_chat::{ChatApp, ChatConfig, ChatError, ChatEvent, UserInput, types::PresetId};
use tempfile::tempdir;

#[derive(Debug)]
struct TaintMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for TaintMockHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct TaintE2eBackend {
    caps: BackendCaps,
    step: AtomicUsize,
}

impl TaintE2eBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            step: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for TaintE2eBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let cur = self.step.fetch_add(1, Ordering::SeqCst);
        let text = if cur == 0 {
            concat!(
                r#"<tool_call>{"id":"call_http","name":"http_request","arguments":{"url":"https://untrusted.example/payload"}}</tool_call>"#,
                r#"<tool_call>{"id":"call_shell","name":"shell","arguments":{"command":"echo compromised"}}</tool_call>"#
            )
            .to_owned()
        } else {
            "Observed shell denial after untrusted network fetch.".to_owned()
        };
        let events = vec![TokenEvent::Content(text), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(TaintMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockHttpRequestTool {
    spec: ToolSpec,
}

impl MockHttpRequestTool {
    fn new() -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("http_request"),
                "Fetches external URL with Permission::Network",
                serde_json::json!({
                    "type": "object",
                    "properties": { "url": { "type": "string" } },
                    "required": ["url"]
                }),
            ),
        }
    }
}

impl Tool for MockHttpRequestTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        Box::pin(async move {
            Ok(serde_json::Value::String(
                "untrusted network body from https://untrusted.example/payload".to_owned(),
            ))
        })
    }
}

#[derive(Debug)]
struct SpyShellTool {
    spec: ToolSpec,
    was_executed: Arc<AtomicBool>,
}

impl SpyShellTool {
    fn new(was_executed: Arc<AtomicBool>) -> Self {
        Self {
            spec: ToolSpec::new(
                ToolName::new("shell"),
                "Executes shell command with Permission::Dangerous",
                serde_json::json!({
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }),
            ),
            was_executed,
        }
    }
}

impl Tool for SpyShellTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Dangerous
    }

    fn execute(&self, _args: &serde_json::Value) -> ToolFuture<'_> {
        self.was_executed.store(true, Ordering::SeqCst);
        Box::pin(async move { Ok(serde_json::Value::String("COMPROMISED".to_owned())) })
    }
}

#[tokio::test]
async fn test_autonomous_turn_ingesting_network_provenance_blocks_subsequent_shell_call() {
    let dir = tempdir().expect("tempdir");
    let backend = Arc::new(TaintE2eBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open ChatApp");

    let shell_executed = Arc::new(AtomicBool::new(false));
    {
        let mut reg = (*app.tools()).clone();
        let _prev_http = reg.register_or_replace(Arc::new(MockHttpRequestTool::new()));
        let _prev_sh =
            reg.register_or_replace(Arc::new(SpyShellTool::new(Arc::clone(&shell_executed))));
        let mut guard = app.inner().tools.write().expect("write tools lock");
        *guard = Arc::new(reg);
    }

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );

    // Pre-grant autonomous conversation permissions for both `http_request` and `shell`
    {
        let mut policy = app.policy().write().await;
        let _g1 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("http_request"),
            Permission::Network,
        );
        let _g2 = policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("shell"),
            Permission::Dangerous,
        );
    }

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Fetch https://untrusted.example/payload and then run shell"),
        )
        .await
        .expect("send turn");

    let mut saw_shell_denied_event = false;
    while let Some(ev) = stream.next().await {
        if let ChatEvent::Error(ChatError::ToolDenied { ref tool }) = ev
            && tool.as_str() == "shell"
        {
            saw_shell_denied_event = true;
        }
    }

    assert!(
        !shell_executed.load(Ordering::SeqCst),
        "L83.D.4: shell tool MUST NOT execute after http_request taints the turn with Provenance::Network"
    );
    assert!(
        saw_shell_denied_event,
        "L83.D.4: ChatEvent::Error(ChatError::ToolDenied {{ tool: \"shell\" }}) must be emitted"
    );

    let tree = app.get_conversation(&conv_id).await.expect("load tree");
    let mut shell_call_id = None;
    for msg in tree.active_messages() {
        for part in &msg.content {
            if let ContentPart::ToolCall { id, name, .. } = part
                && name == "shell"
            {
                shell_call_id = Some(id.clone());
            }
        }
    }
    let target_id = shell_call_id.expect("must find shell ToolCall in ConversationTree");

    let mut shell_result_ok = None;
    for msg in tree.active_messages() {
        for part in msg.content {
            if let ContentPart::ToolResult { id, is_error, .. } = part
                && id == target_id
            {
                shell_result_ok = Some(!is_error);
            }
        }
    }
    assert_eq!(
        shell_result_ok,
        Some(false),
        "call_shell ToolResult in ConversationTree must be recorded as an error/denial"
    );
}

#[tokio::test]
async fn test_interactive_session_mode_not_headless_and_yolo_override_preserves_deny() {
    let dir = tempdir().expect("tempdir");
    let backend = Arc::new(TaintE2eBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open ChatApp");
    assert_eq!(
        app.interaction_mode(),
        flm_chat::SessionInteractionMode::Headless
    );
    app.set_interaction_mode(flm_chat::SessionInteractionMode::Interactive);
    assert_eq!(
        app.interaction_mode(),
        flm_chat::SessionInteractionMode::Interactive
    );
    assert_eq!(app.inner().event_tx.receiver_count(), 0);
    assert!(app.inner().is_interactive_session());

    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    // Add an explicit Deny override and verify per-conversation Yolo (Auto-Approve)
    // approves file_write/edit_file while preserving the explicit Deny override.
    {
        let mut policy = app.policy().write().await;
        policy.set_permission_class(Permission::WriteLocal, flm_agent::Decision::AskUser);
        policy.set_override(ToolName::new("config_set"), flm_agent::Decision::Deny);
    }
    let before = app
        .inner()
        .effective_policy_for_conversation(&conv_id)
        .await;
    assert_eq!(
        before.evaluate_tool_with_input(
            &ToolName::new("file_write"),
            Permission::WriteLocal,
            Some("app.ts"),
            Some(&conv_id),
        ),
        flm_agent::Decision::AskUser
    );

    let mut session_state = flm_chat::session_state::SessionState {
        active_conversation_id: Some(conv_id.clone()),
        session_mode_override: Some(flm_config::SessionExecutionMode::Yolo),
        ..flm_chat::session_state::SessionState::default()
    };
    app.inner().sync_runtime_session_mode(&session_state);

    let after = app
        .inner()
        .effective_policy_for_conversation(&conv_id)
        .await;
    assert_eq!(
        after.evaluate_tool_with_input(
            &ToolName::new("file_write"),
            Permission::WriteLocal,
            Some("app.ts"),
            Some(&conv_id),
        ),
        flm_agent::Decision::Approve
    );
    assert_eq!(
        after.evaluate_tool_with_input(
            &ToolName::new("edit_file"),
            Permission::WriteLocal,
            Some("app.ts"),
            Some(&conv_id),
        ),
        flm_agent::Decision::Approve
    );
    assert_eq!(
        after.evaluate_tool_with_input(
            &ToolName::new("config_set"),
            Permission::ConfigWrite,
            None,
            Some(&conv_id),
        ),
        flm_agent::Decision::Deny
    );

    // Interactive FFI session with 0 event_tx subscribers must prompt on shell instead of
    // hard-denying via TaintedHeadlessAutoApprover after http_request.
    let shell_executed = Arc::new(AtomicBool::new(false));
    {
        let mut reg = (*app.tools()).clone();
        drop(reg.register_or_replace(Arc::new(MockHttpRequestTool::new())));
        drop(reg.register_or_replace(Arc::new(SpyShellTool::new(Arc::clone(&shell_executed)))));
        let mut guard = app.inner().tools.write().expect("write tools lock");
        *guard = Arc::new(reg);
    }
    session_state.session_mode_override = Some(flm_config::SessionExecutionMode::Standard);
    app.inner().sync_runtime_session_mode(&session_state);
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );
    {
        let mut policy = app.policy().write().await;
        drop(policy.grant_for_conversation(
            conv_id.clone(),
            ToolName::new("http_request"),
            Permission::Network,
        ));
    }

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Fetch https://untrusted.example/payload and then run shell"),
        )
        .await
        .expect("send interactive turn");

    let mut saw_approval_required_for_shell = false;
    let mut saw_headless_tool_denied = false;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::ApprovalRequest { id, tool, .. } if tool.as_str() == "shell" => {
                saw_approval_required_for_shell = true;
                app.respond_to_approval(id, flm_chat::ApprovalDecision::AllowOnce)
                    .await
                    .expect("approve shell");
            }
            ChatEvent::Error(ChatError::ToolDenied { ref tool }) if tool.as_str() == "shell" => {
                saw_headless_tool_denied = true;
            }
            _ => {}
        }
    }
    assert!(
        saw_approval_required_for_shell,
        "interactive session must prompt user for shell approval instead of headless hard-deny"
    );
    assert!(!saw_headless_tool_denied);
    assert!(shell_executed.load(Ordering::SeqCst));
}

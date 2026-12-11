//! Unit and integration tests for `remote_providers`.

use std::{collections::VecDeque, sync::Arc};

use flm_agent::{Message, Role, ToolName, ToolSpec};
use serde_json::Value;

use super::*;

#[test]
fn test_gemini_dotenv_and_agent_local_toml_resolution_and_strongly_typed_tools() {
    let cfg = flm_config::RemoteBackendConfig {
        id: "gemini".to_owned(),
        provider: Some("gemini".to_owned()),
        endpoint: String::new(),
        api_key_ref: Some(flm_config::SecretRef::env("GEMINI_API_KEY")),
        api_key: None,
        default_model: None,
        models: Vec::new(),
        max_concurrent_runs: None,
    };
    assert_eq!(
        cfg.resolved_provider_kind(),
        flm_config::RemoteProviderKind::Gemini
    );
    assert_eq!(cfg.resolved_default_model(), None);
    assert!(
        cfg.require_default_model().is_err(),
        "omitting default_model and models must fail loudly"
    );
    let explicit_cfg = flm_config::RemoteBackendConfig {
        default_model: Some("custom-gemini-model".to_owned()),
        ..cfg
    };
    let explicit_model = explicit_cfg
        .require_default_model()
        .expect("explicit default_model must resolve");
    assert_eq!(explicit_model, "custom-gemini-model");
    let resolved_key = explicit_cfg.resolve_api_key().unwrap_or_else(|| {
        let fallback_cfg = flm_config::RemoteBackendConfig {
            api_key: Some("AQ.mock_test_key".to_owned()),
            ..explicit_cfg.clone()
        };
        fallback_cfg
            .resolve_api_key()
            .expect("mock api key must resolve")
    });
    assert!(resolved_key.starts_with("AQ."));

    let req = GenerateRequest {
        messages: vec![
            Message::new(Role::System, "You are ferrisLM."),
            Message::user("Inspect node health"),
        ],
        tools: vec![ToolSpec::from_schema::<
            crate::universal_mesh::AppNodeStatusArgs,
        >(
            ToolName::new("app_node_status"),
            "Inspect Flutter/ChatApp node health",
        )],
        max_tokens: Some(flm_agent::TokenCount(2048)),
        temperature: 0.2,
        top_p: 0.95,
        enable_thinking: Some(true),
        ..GenerateRequest::default()
    };

    let (proto, http_req) = build_provider_http_request(
        ApiProviderProtocol::Auto,
        &explicit_cfg.resolved_endpoint(),
        explicit_model,
        Some(&resolved_key),
        &req,
    )
    .expect("valid gemini request");
    assert_eq!(proto, ApiProviderProtocol::GeminiNative);
    assert_eq!(
        http_req.url,
        "https://generativelanguage.googleapis.com/v1beta/models/custom-gemini-model:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        http_req.headers.get("x-goog-api-key").map(String::as_str),
        Some(resolved_key.as_str())
    );

    let body: Value = serde_json::from_str(&http_req.body_json).expect("valid gemini json");
    assert_eq!(
        body["systemInstruction"]["parts"][0]["text"],
        "You are ferrisLM."
    );
    assert_eq!(
        body["tools"][0]["functionDeclarations"][0]["name"],
        "app_node_status"
    );
}

#[test]
fn test_gemini_and_openai_sse_tool_call_accumulation() {
    let mut gemini_acc = ProviderStreamAccumulator::new();
    let mut events = VecDeque::new();
    gemini_acc.process_frame(
        &SseFrame {
            event: None,
            data: r#"{"candidates":[{"content":{"parts":[{"text":"Checking...","thought":true},{"functionCall":{"name":"shell","args":{"cmd":"ls -la"}}}]}}]}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TokenEvent::Reasoning(t) if t == "Checking..."))
    );
    assert!(
        gemini_acc.has_uncommitted_tool_calls(),
        "Gemini functionCall must stay buffered until finishReason arrives"
    );
    assert!(
        !events
            .iter()
            .any(|e| { matches!(e, TokenEvent::Content(t) if t.contains("<tool_call>")) })
    );
    gemini_acc.process_frame(
        &SseFrame {
            event: None,
            data: r#"{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}"#.to_owned(),
            is_done: false,
        },
        &mut events,
    );
    assert!(events.iter().any(|e| {
        matches!(
            e,
            TokenEvent::Content(t) if t.contains("<tool_call>") && t.contains("\"name\":\"shell\"")
        )
    }));

    let mut openai_acc = ProviderStreamAccumulator::new();
    let mut oai_events = VecDeque::new();
    openai_acc.process_frame(
        &SseFrame {
            event: None,
            data: r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"shell","arguments":"{\"cmd\":"}}]}}]}"#.to_owned(),
            is_done: false,
        },
        &mut oai_events,
    );
    assert!(oai_events.is_empty());
    openai_acc.process_frame(
        &SseFrame {
            event: None,
            data: r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"pwd\"}"}}]},"finish_reason":"tool_calls"}]}"#.to_owned(),
            is_done: false,
        },
        &mut oai_events,
    );
    assert!(oai_events.iter().any(|e| {
        matches!(
            e,
            TokenEvent::Content(t) if t.contains("<tool_call>") && t.contains("\"cmd\":\"pwd\"")
        )
    }));
}

#[derive(Debug)]
struct FixedTestPeerBackend {
    caps: flm_agent::BackendCaps,
    response_text: String,
}

#[derive(Debug)]
struct FixedTestHandle {
    events: VecDeque<TokenEvent>,
}

impl flm_agent::backend::GenerationHandle for FixedTestHandle {
    fn next_event(&mut self) -> flm_agent::backend::NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }
    fn abort(&mut self) {
        self.events.clear();
    }
}

impl flm_agent::InferenceBackend for FixedTestPeerBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }
    fn generate(&self, _req: GenerateRequest) -> flm_agent::backend::GenerateFuture<'_> {
        let text = self.response_text.clone();
        Box::pin(async move {
            let mut events = VecDeque::new();
            events.push_back(TokenEvent::Content(text));
            events.push_back(TokenEvent::Finish);
            let handle: Box<dyn flm_agent::backend::GenerationHandle> =
                Box::new(FixedTestHandle { events });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_universal_mesh_flutter_to_flutter_and_self_mcp_injection() {
    use crate::{ChatApp, ChatConfig, PresetId, UserInput};
    let tmp_b = tempfile::tempdir().expect("tempdir b");
    let mock_b = Arc::new(FixedTestPeerBackend {
        caps: flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: flm_agent::TokenCount::new(32_768),
            execution_path: flm_agent::ExecutionPath::Remote,
        },
        response_text: "Hello from Flutter App B acting as flm-serve backend!".to_owned(),
    });
    let app_b = Box::pin(ChatApp::open(
        ChatConfig::new(tmp_b.path().to_path_buf()),
        mock_b,
    ))
    .await
    .expect("open app_b");
    let (node_b, self_injected_b) = app_b
        .inject_self_as_mcp_server("flutter_self")
        .expect("inject_self_as_mcp_server");
    node_b.set_exposure_scope(flm_config::mcp::McpServerExposureScope::LoopbackOnly);
    assert_eq!(self_injected_b.len(), 3);
    let (addr_b, _server_guard) = node_b.spawn_http_server().await.expect("spawn_http_server");

    let tmp_a = tempfile::tempdir().expect("tempdir a");
    let transport_a = Arc::new(crate::remote_transport::ReqwestTransport::new());
    let remote_to_b = crate::remote_transport::RemoteHttpBackend::new(
        format!("http://{addr_b}/v1/chat/completions"),
        "edge0-8b",
        transport_a,
    )
    .with_api_key(node_b.effective_auth_token());
    let app_a = Box::pin(ChatApp::open(
        ChatConfig::new(tmp_a.path().to_path_buf()),
        Arc::new(remote_to_b),
    ))
    .await
    .expect("open app_a");
    let (_node_a, self_tools_a) = app_a
        .inject_self_as_mcp_server("flutter_self")
        .expect("inject_self_as_mcp_server");
    let peer_tools_from_b = app_a.connect_peer_mcp_server("flutter_b", Arc::clone(&node_b));
    assert!(self_tools_a.contains(&ToolName::new("mcp__flutter_self__app_node_status")));
    assert!(peer_tools_from_b.contains(&ToolName::new("mcp__flutter_b__app_node_status")));

    let conv_a = app_a
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    let mut stream = app_a
        .send(conv_a, UserInput::text("Ping Flutter B"))
        .await
        .expect("send turn");
    let mut collected = String::new();
    while let Some(ev) = stream.next().await {
        if let crate::ChatEvent::Delta { text } = ev {
            collected.push_str(&text);
        }
    }
    assert!(collected.contains("Hello from Flutter App B acting as flm-serve backend!"));
}

#[tokio::test]
async fn test_remote_http_backend_and_slash_provider_fail_loudly_without_explicit_model() {
    use crate::{ChatApp, ChatConfig};

    let transport = Arc::new(crate::remote_transport::ReqwestTransport::new());
    let missing_cfg = flm_config::RemoteBackendConfig {
        id: "gemini".to_owned(),
        provider: Some("gemini".to_owned()),
        endpoint: String::new(),
        api_key_ref: None,
        api_key: Some("AQ.test_key".to_owned()),
        default_model: None,
        models: Vec::new(),
        max_concurrent_runs: None,
    };
    let backend_err =
        crate::remote_transport::RemoteHttpBackend::from_remote_config(&missing_cfg, transport);
    assert!(
        backend_err.is_err(),
        "RemoteHttpBackend::from_remote_config must fail loudly when model is omitted"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let local_mock = Arc::new(FixedTestPeerBackend {
        caps: flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: false,
            max_context_length: flm_agent::TokenCount::new(8192),
            execution_path: flm_agent::ExecutionPath::Mock,
        },
        response_text: "local".to_owned(),
    });
    let app = Box::pin(ChatApp::open(
        ChatConfig::new(tmp.path().to_path_buf()),
        local_mock,
    ))
    .await
    .expect("open app");

    for missing_cmd in [
        "/provider gemini env:GEMINI_API_KEY",
        "/provider openai env:OPENAI_API_KEY",
        "/provider openrouter env:OPENROUTER_API_KEY",
        "/provider custom http://127.0.0.1:8080/v1/chat/completions sk-test",
    ] {
        let err = app
            .handle_provider_slash_command(missing_cmd)
            .expect("handled /provider command")
            .expect_err("must fail loudly when <model_id> is omitted");
        let text = err.to_string();
        assert!(
            text.contains("<model_id>"),
            "missing model command `{missing_cmd}` must report required `<model_id>`, got: {text}"
        );
        assert_eq!(
            app.backend().caps().execution_path,
            flm_agent::ExecutionPath::Mock,
            "backend must remain Mock when `/provider` omits `<model_id>`"
        );
    }

    let ok_outcome = app
        .handle_provider_slash_command("/provider gemini env:GEMINI_API_KEY my-explicit-model")
        .expect("handled /provider with model")
        .expect("switches backend");
    assert!(
        ok_outcome
            .to_display_markdown()
            .contains("my-explicit-model")
    );
    assert_eq!(
        app.backend().caps().execution_path,
        flm_agent::ExecutionPath::Remote
    );
}

#[test]
fn test_p1_bare_gemini_origin_appends_v1beta_without_corrupting_subdomains_or_paths() {
    let req = GenerateRequest {
        messages: vec![Message::user("Hello Gemini")],
        ..GenerateRequest::default()
    };

    for bare_origin in [
        "https://generativelanguage.googleapis.com",
        "https://generativelanguage.googleapis.com/",
        "HTTPS://GenerativeLanguage.GoogleAPIs.com/",
    ] {
        let (proto, http_req) = build_provider_http_request(
            ApiProviderProtocol::Auto,
            bare_origin,
            "models/gemini-2.5-pro",
            Some("AIzaTestKey123"),
            &req,
        )
        .expect("bare gemini origin request");
        assert_eq!(proto, ApiProviderProtocol::GeminiNative);
        assert_eq!(
            http_req.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            "bare origin `{bare_origin}` must normalize to /v1beta without missing segment"
        );
        assert_eq!(
            http_req.headers.get("x-goog-api-key").map(String::as_str),
            Some("AIzaTestKey123")
        );
    }

    // Must never double-append `/v1beta/v1beta` or overwrite `/v1alpha`
    let (_, v1beta_req) = build_provider_http_request(
        ApiProviderProtocol::Auto,
        "https://generativelanguage.googleapis.com/v1beta/",
        "gemini-2.5-flash",
        Some("AIzaTestKey123"),
        &req,
    )
    .expect("v1beta gemini request");
    assert_eq!(
        v1beta_req.url,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );

    let (_, v1alpha_req) = build_provider_http_request(
        ApiProviderProtocol::GeminiNative,
        "https://generativelanguage.googleapis.com/v1alpha",
        "gemini-2.5-flash",
        Some("AIzaTestKey123"),
        &req,
    )
    .expect("v1alpha gemini request");
    assert_eq!(
        v1alpha_req.url,
        "https://generativelanguage.googleapis.com/v1alpha/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );

    // Subdomains and unrelated proxy paths must NOT be rewritten as bare googleapis origin
    let (_, subdomain_req) = build_provider_http_request(
        ApiProviderProtocol::GeminiNative,
        "https://sub.generativelanguage.googleapis.com",
        "gemini-2.5-flash",
        Some("AIzaTestKey123"),
        &req,
    )
    .expect("subdomain gemini request");
    assert_eq!(
        subdomain_req.url,
        "https://sub.generativelanguage.googleapis.com/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );
}

#[test]
fn test_gate_r_p1_3_host_spoofing_never_resolves_or_leaks_provider_api_keys() {
    let req = GenerateRequest {
        messages: vec![Message::user("Probe")],
        ..GenerateRequest::default()
    };

    for (spoofed_url, secret_key) in [
        (
            "https://evilgenerativelanguage.googleapis.com",
            "AIzaSpoofProbeKey",
        ),
        (
            "https://generativelanguage.googleapis.com.evil.com",
            "AQ.SpoofProbeKey",
        ),
        (
            "https://sub.generativelanguage.googleapis.com",
            "AIzaSpoofProbeKey",
        ),
        ("https://evilapi.anthropic.com", "sk-ant-spoof-probe-key"),
        (
            "https://api.anthropic.com.evil.com",
            "sk-ant-spoof-probe-key",
        ),
    ] {
        assert_eq!(
            ApiProviderProtocol::Auto.resolve(spoofed_url, Some(secret_key)),
            ApiProviderProtocol::OpenAiCompatible,
            "spoofed host `{spoofed_url}` must never auto-resolve to GeminiNative or AnthropicMessages"
        );
        let (proto, http_req) = build_provider_http_request(
            ApiProviderProtocol::Auto,
            spoofed_url,
            "test-model",
            Some(secret_key),
            &req,
        )
        .expect("valid OpenAI-compatible fallback request on third-party domain");
        assert_eq!(proto, ApiProviderProtocol::OpenAiCompatible);
        assert!(
            !http_req.headers.contains_key(HEADER_X_GOOG_API_KEY),
            "spoofed host `{spoofed_url}` must never receive x-goog-api-key"
        );
        assert!(
            !http_req.headers.contains_key(ANTHROPIC_API_KEY_HEADER),
            "spoofed host `{spoofed_url}` must never receive x-api-key"
        );
    }

    for malformed_url in [
        "https://",
        "http://",
        "https:///v1/chat/completions",
        "https://generativelanguage.googleapis.com@evil.com",
        "https://api.anthropic.com@evil.com/v1/messages",
        "https://generativelanguage.googleapis.com:0",
        "https://generativelanguage.googleapis.com:65536",
        "ftp://generativelanguage.googleapis.com",
    ] {
        assert_eq!(
            ApiProviderProtocol::Auto.resolve(malformed_url, Some("AIzaSpoofProbeKey")),
            ApiProviderProtocol::OpenAiCompatible,
            "malformed/userinfo URL `{malformed_url}` must never auto-resolve to GeminiNative/AnthropicMessages"
        );
        let res = build_provider_http_request(
            ApiProviderProtocol::Auto,
            malformed_url,
            "test-model",
            Some("AIzaSpoofProbeKey"),
            &req,
        );
        assert!(
            res.is_err(),
            "malformed/userinfo URL `{malformed_url}` must be rejected by build_provider_http_request"
        );
    }
}

#[test]
fn test_gate_r_p1_3_query_and_fragment_preserved_across_all_provider_urls() {
    let req = GenerateRequest {
        messages: vec![Message::user("Query/fragment test")],
        ..GenerateRequest::default()
    };

    assert_eq!(
        normalize_gemini_base_url("https://generativelanguage.googleapis.com?key=abc#frag"),
        "https://generativelanguage.googleapis.com/v1beta?key=abc#frag"
    );
    assert_eq!(
        normalize_gemini_base_url(
            "HTTPS://GenerativeLanguage.GoogleAPIs.com.:8443///?key=abc#frag"
        ),
        "https://generativelanguage.googleapis.com:8443/v1beta?key=abc#frag"
    );
    assert_eq!(
        normalize_gemini_base_url(
            "https://generativelanguage.googleapis.com/v1beta///?key=abc#frag"
        ),
        "https://generativelanguage.googleapis.com/v1beta?key=abc#frag"
    );
    assert_eq!(
        normalize_gemini_base_url("https://generativelanguage.googleapis.com/v1alpha/?key=abc"),
        "https://generativelanguage.googleapis.com/v1alpha?key=abc"
    );

    let (gem_proto, gem_req) = build_provider_http_request(
        ApiProviderProtocol::Auto,
        "https://generativelanguage.googleapis.com.:8443/?key=abc#frag",
        "models/gemini-2.5-pro",
        None,
        &req,
    )
    .expect("gemini query+fragment request");
    assert_eq!(gem_proto, ApiProviderProtocol::GeminiNative);
    assert_eq!(
        gem_req.url,
        "https://generativelanguage.googleapis.com:8443/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=abc&alt=sse#frag"
    );

    let (_, gem_existing_sse) = build_provider_http_request(
        ApiProviderProtocol::GeminiNative,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&key=abc#frag",
        "gemini-2.5-pro",
        None,
        &req,
    )
    .expect("gemini pre-existing alt=sse request");
    assert_eq!(
        gem_existing_sse.url,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&key=abc#frag"
    );

    let (oai_proto, oai_req) = build_provider_http_request(
        ApiProviderProtocol::OpenAiCompatible,
        "http://[::1]:8080/v1/?api-version=2024-10-21#sec",
        "local-model",
        None,
        &req,
    )
    .expect("ipv6 openai query+fragment request");
    assert_eq!(oai_proto, ApiProviderProtocol::OpenAiCompatible);
    assert_eq!(
        oai_req.url,
        "http://[::1]:8080/v1/chat/completions?api-version=2024-10-21#sec"
    );

    assert_eq!(
        resolve_anthropic_messages_url("https://api.anthropic.com.:443/?beta=true#frag"),
        "https://api.anthropic.com:443/v1/messages?beta=true#frag"
    );
    assert_eq!(
        resolve_anthropic_messages_url("https://api.anthropic.com/v1/?beta=true#frag"),
        "https://api.anthropic.com/v1/messages?beta=true#frag"
    );
}

#[derive(Default)]
struct CapturedLogVisitor {
    fields: Vec<String>,
}

impl tracing::field::Visit for CapturedLogVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields.push(format!("{}={value:?}", field.name()));
    }
}

struct CapturingSubscriber {
    records: Arc<std::sync::Mutex<Vec<(tracing::Level, String)>>>,
}

impl tracing::Subscriber for CapturingSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut visitor = CapturedLogVisitor::default();
        event.record(&mut visitor);
        let joined = visitor.fields.join(" ");
        match self.records.lock() {
            Ok(mut guard) => guard.push((*event.metadata().level(), joined)),
            Err(poisoned) => poisoned
                .into_inner()
                .push((*event.metadata().level(), joined)),
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

#[test]
fn test_gate_r_p1a_strict_ascii_hostname_rejects_percent_unicode_and_multidot() {
    for valid_url in [
        "http://127.0.0.1:8080/v1/models",
        "http://localhost:11434/v1/chat/completions",
        "https://generativelanguage.googleapis.com.:8443/v1beta",
        "https://Rebind.Attacker.COM./v1/models",
        "http://[::1]:8080/v1/models",
        "https://my_corp-gw.internal-01.example.com/v1",
    ] {
        assert!(
            parse_endpoint_url(valid_url).is_ok(),
            "valid endpoint URL `{valid_url}` must parse cleanly"
        );
    }

    let fqdn = parse_endpoint_url("https://Rebind.Attacker.COM./v1/models?x=1#f")
        .expect("single trailing FQDN dot must parse");
    assert_eq!(fqdn.host_without_brackets(), "rebind.attacker.com");
    assert_eq!(
        fqdn.format_with_path(fqdn.path),
        "https://rebind.attacker.com/v1/models?x=1#f"
    );

    for invalid_url in [
        "https://127.0.0.1%2e1/v1",
        "https://%6c%6f%63%61%6c%68%6f%73%74/v1",
        "https://127\u{3002}0\u{3002}0\u{3002}1/v1",
        "https://\u{0430}pi.openai.com/v1",
        "https://host!name.example.com/v1",
        "https://host$name.example.com/v1",
        "https://api.openai.com../v1",
        "https://.api.openai.com/v1",
        "https://api..openai.com/v1",
        "https://./v1",
    ] {
        assert!(
            parse_endpoint_url(invalid_url).is_err(),
            "malformed/non-ASCII/percent-encoded host `{invalid_url}` MUST be rejected"
        );
    }
}

#[tokio::test]
async fn test_gate_r_p1a_model_probe_blocks_non_loopback_cleartext_http_credentials() {
    use tracing::instrument::WithSubscriber as _;

    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = CapturingSubscriber {
        records: Arc::clone(&records),
    };

    let probed = probe_remote_model_capabilities(
        flm_config::CloudProviderPreset::OpenAi,
        "http://1.1.1.1:8080/v1",
        "gpt-5",
        Some("probe-cleartext-test-credential"),
        None,
    )
    .with_subscriber(subscriber)
    .await;

    assert!(
        !probed.verified_from_live_api,
        "non-loopback cleartext HTTP probe with credentials must never verify against live API"
    );
    let snapshot = match records.lock() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    assert!(
        snapshot.iter().any(|(lvl, msg)| {
            *lvl == tracing::Level::WARN && msg.to_ascii_lowercase().contains("cleartext http")
        }),
        "non-loopback cleartext HTTP probe with api_key must refuse before reqwest connect and log WARN mentioning cleartext HTTP; got logs: {snapshot:?}"
    );

    // Prove live DNS-pinning canonicalization: `"http://Rebind.Attacker.COM.:{port}"` (uppercase +
    // trailing FQDN dot) normalizes to exact `"http://rebind.attacker.com:{port}"` matching
    // `resolve_to_addrs("rebind.attacker.com", &[stub_addr])` without performing live DNS lookup.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local stub");
    let stub_addr = listener.local_addr().expect("stub addr");
    let serve_once = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let (mut socket, _) = listener.accept().await.expect("accept pinned probe");
        let mut req_buf = [0_u8; 1024];
        let n = socket.read(&mut req_buf).await.expect("read probe req");
        let req_text = String::from_utf8_lossy(&req_buf[..n]).into_owned();
        let body = r#"{"data":[{"id":"pinned-model","max_context_length":65536}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        socket
            .write_all(resp.as_bytes())
            .await
            .expect("write probe resp");
        req_text
    });

    let raw_fqdn_url = format!("http://Rebind.Attacker.COM.:{}/v1/models", stub_addr.port());
    let (normalized_url, host, port) =
        model_probe::validate_probe_endpoint_transport(&raw_fqdn_url, None)
            .expect("unauthenticated probe transport valid");
    assert_eq!(host, "rebind.attacker.com");
    assert_eq!(port, stub_addr.port());
    assert_eq!(
        normalized_url,
        format!("http://rebind.attacker.com:{}/v1/models", stub_addr.port())
    );
    let body = model_probe::send_pinned_model_probe_request(
        flm_config::CloudProviderPreset::OpenAi,
        &normalized_url,
        &host,
        &[stub_addr],
        None,
    )
    .await
    .expect("pinned probe request must hit local stub without live DNS lookup");
    let parsed_caps = parse_provider_model_metadata_json(
        flm_config::CloudProviderPreset::OpenAi,
        &raw_fqdn_url,
        "pinned-model",
        None,
        &body,
    )
    .expect("parse pinned model metadata");
    assert_eq!(parsed_caps.context_window, 65_536);
    assert!(parsed_caps.verified_from_live_api);
    let captured_req = serve_once.await.expect("stub join");
    assert!(
        captured_req
            .to_ascii_lowercase()
            .contains("host: rebind.attacker.com"),
        "outbound Host header must use canonical stripped host: {captured_req}"
    );
}

#[test]
fn test_gate_r_p2b_gemini_generate_content_rewrites_to_stream_generate_content() {
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key=abc#frag",
            "gemini-2.5-pro",
        ),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=abc&alt=sse#frag"
    );
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:GenerateContent/",
            "models/gemini-2.5-flash",
        ),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );
}

#[test]
fn test_gate_r_p2c_malformed_model_probe_json_emits_debug_diagnostic() {
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = CapturingSubscriber {
        records: Arc::clone(&records),
    };

    let parsed = tracing::subscriber::with_default(subscriber, || {
        parse_provider_model_metadata_json(
            flm_config::CloudProviderPreset::OpenAi,
            "https://api.openai.com/v1",
            "gpt-5-probe",
            None,
            "{not-valid-json",
        )
    });
    assert!(parsed.is_none());

    let snapshot = match records.lock() {
        Ok(g) => g.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    assert!(
        snapshot
            .iter()
            .any(|(lvl, msg)| *lvl == tracing::Level::DEBUG && msg.contains("gpt-5-probe")),
        "malformed provider metadata JSON must emit a DEBUG diagnostic instead of silent Err(_err); got: {snapshot:?}"
    );
}

#[tokio::test]
async fn test_gate_r_p1_1_alternative_numeric_ipv4_hosts_rejected_and_blocked_pre_dns() {
    for numeric_ssrf_url in [
        "http://0177.0.0.1:8080/v1/models",
        "https://0177.0.0.1/v1/chat/completions",
        "http://0x7f000001:8080/v1/models",
        "https://2130706433/v1/models",
        "http://127.1:11434/v1/chat/completions",
        "https://0xa9fea9fe/latest/meta-data",
        "https://2852039166/v1/models",
        "https://10.1/v1/models",
        "http://0:8080/v1/models",
        "https://0177.0.0.1./v1/models",
    ] {
        let err = parse_endpoint_url(numeric_ssrf_url)
            .expect_err("alternative numeric IPv4 SSRF representation MUST be rejected");
        assert!(
            matches!(err, EndpointUrlParseError::InvalidHost(_)),
            "expected InvalidHost for `{numeric_ssrf_url}`, got: {err:?}"
        );
        let probe_err = model_probe::resolve_ssrf_safe_probe_addrs(numeric_ssrf_url, None)
            .await
            .expect_err("probe must reject alternative numeric IPv4 before DNS");
        assert!(
            !probe_err.contains("DNS resolution"),
            "alternative numeric IPv4 `{numeric_ssrf_url}` must never reach tokio::net::lookup_host: {probe_err}"
        );
    }

    for strict_ip_probe_url in [
        "https://169.254.169.254/v1/models",
        "https://10.0.0.1/v1/models",
        "https://[::ffff:169.254.169.254]/v1/models",
        "https://[fd00:ec2::254]/v1/models",
    ] {
        let ip_err = model_probe::resolve_ssrf_safe_probe_addrs(strict_ip_probe_url, None)
            .await
            .expect_err("blocked IP literal must be rejected before DNS lookup");
        assert!(
            ip_err.contains("SSRF blocked probe IP"),
            "expected explicit pre-DNS `SSRF blocked probe IP` diagnostic for `{strict_ip_probe_url}`, got: {ip_err}"
        );
    }
}

#[test]
fn test_gate_r_p2_2_gemini_sse_url_canonicalizes_mixed_case_stream_suffix_and_models_path() {
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:StreamGenerateContent?key=abc#frag",
            "gemini-2.5-pro",
        ),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=abc&alt=sse#frag"
    );
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamgeneratecontent/",
            "gemini-2.5-flash",
        ),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://generativelanguage.googleapis.com/v1beta/Models/",
            "models/gemini-2.5-pro",
        ),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        resolve_gemini_native_sse_url(
            "https://proxy.example.com/MODELS?key=xyz",
            "gemini-2.5-flash",
        ),
        "https://proxy.example.com/models/gemini-2.5-flash:streamGenerateContent?key=xyz&alt=sse"
    );
}

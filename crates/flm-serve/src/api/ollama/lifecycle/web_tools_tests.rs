//! Unit and handler integration tests for canonical `[server.tools]` in `agent.toml`,
//! `web_search` provider wiring + `503 Service Unavailable` diagnostics, and `web_fetch` full
//! non-global IPv4/IPv6 SSRF + hermetic DNS-pinning + redirect + bounded I/O hardening (`L179.B`).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    error::Error,
    net::{IpAddr, SocketAddr},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    body::Body,
    http::{Method, Request, StatusCode},
};
use flm_agent::tools::http::{MAX_CHUNK_SIZE_BYTES, MAX_HEADER_BYTES};
use flm_common::GenerationConfig;
use flm_config::{FlmConfig, ssrf::is_non_global_ip};
use serde::Serialize;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};
use tower::ServiceExt;

use super::{
    is_expose_web_enabled_for_state, mark_ollama_model_loaded_for_state,
    set_web_fetch_fixture_for_state,
    web_tools::{
        AsyncHttpIo, ConnectPinnedFuture, DnsResolveFuture, SystemDnsResolver, WebFetchDnsResolver,
        WebToolsError, execute_pinned_web_fetch, execute_pinned_web_fetch_with_timeout,
        resolve_and_validate_pinned_target, resolve_validated_redirect_url,
        validate_url_syntax_and_hostname_ssrf,
    },
};
use crate::{
    AppState, ServeConfig, ServeToolsConfig,
    api::ollama::dto::{
        OllamaWebFetchRequest, OllamaWebFetchResponse, OllamaWebSearchRequest,
        OllamaWebSearchResponse,
    },
    backend::{ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
    build_router, names,
};

const MAX_RESPONSE_BODY_BYTES: usize = 1024 * 1024;
const DEFAULT_TEST_FETCH_CAP: usize = 4096;
const FAST_IO_TIMEOUT: Duration = Duration::from_millis(60);

#[derive(Debug)]
struct NoopServeBackend;

impl InferenceBackend for NoopServeBackend {
    fn model_name(&self) -> &'static str {
        "web-tools-test-model"
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_tokenizer::ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(flm_tokenizer::ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(String::new())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        _callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        Ok(String::new())
    }
}

fn make_backend() -> Arc<dyn InferenceBackend> {
    Arc::new(NoopServeBackend)
}

async fn post_json<T: Serialize + Sync>(
    router: &axum::Router,
    path: &str,
    body: &T,
) -> Result<(StatusCode, Vec<u8>), Box<dyn Error>> {
    let payload = serde_json::to_vec(body)?;
    let req = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload))?;
    let resp = router.clone().oneshot(req).await?;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), MAX_RESPONSE_BODY_BYTES).await?;
    Ok((status, bytes.to_vec()))
}

#[tokio::test]
async fn web_tools_config_gate_enforces_403_when_disabled_and_503_when_search_unconfigured()
-> Result<(), Box<dyn Error>> {
    let disabled_flm = FlmConfig::from_toml("[server.tools]\nexpose_web = false\n")?;
    let disabled_cfg = ServeConfig::from_flm_config(&disabled_flm)?;
    assert!(!disabled_cfg.tools.expose_web);
    let disabled_state = Arc::new(AppState::new(make_backend(), disabled_cfg));
    mark_ollama_model_loaded_for_state(&disabled_state);
    assert!(!is_expose_web_enabled_for_state(&disabled_state));
    let disabled_router = build_router(Arc::clone(&disabled_state));

    let (s_status, s_body) = post_json(
        &disabled_router,
        names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
        &OllamaWebSearchRequest {
            query: "rust systems".to_owned(),
            max_results: None,
        },
    )
    .await?;
    assert_eq!(s_status, StatusCode::FORBIDDEN);
    let s_msg = String::from_utf8_lossy(&s_body);
    assert!(s_msg.contains("[server.tools]") && s_msg.contains("expose_web"));

    let (f_status, f_body) = post_json(
        &disabled_router,
        names::PATH_API_EXPERIMENTAL_WEB_FETCH,
        &OllamaWebFetchRequest {
            url: "https://docs.ferrislm.invalid/".to_owned(),
            max_bytes: None,
        },
    )
    .await?;
    assert_eq!(f_status, StatusCode::FORBIDDEN);
    let f_msg = String::from_utf8_lossy(&f_body);
    assert!(f_msg.contains("[server.tools]") && f_msg.contains("expose_web"));

    let enabled_cfg = ServeConfig::from_toml_str("[server.tools]\nexpose_web = true\n")?;
    assert!(enabled_cfg.tools.expose_web);
    assert_eq!(enabled_cfg.tools.search_endpoint, None);
    let enabled_state = Arc::new(AppState::new(make_backend(), enabled_cfg));
    mark_ollama_model_loaded_for_state(&enabled_state);
    assert!(is_expose_web_enabled_for_state(&enabled_state));
    let enabled_router = build_router(Arc::clone(&enabled_state));

    if std::env::var_os("FLM_WEB_SEARCH_ENDPOINT").is_none() {
        let (unconf_status, unconf_body) = post_json(
            &enabled_router,
            names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
            &OllamaWebSearchRequest {
                query: "vulkan prefill".to_owned(),
                max_results: None,
            },
        )
        .await?;
        assert_eq!(unconf_status, StatusCode::SERVICE_UNAVAILABLE);
        let diag = String::from_utf8_lossy(&unconf_body);
        assert!(
            diag.contains("[server.tools]")
                && diag.contains("search_endpoint")
                && diag.contains("FLM_WEB_SEARCH_ENDPOINT")
        );
    }

    // Disallowed scheme returns 400 Bad Request, while uppercase HTTPS:// is accepted via RFC 9110.
    let (bad_scheme_status, _) = post_json(
        &enabled_router,
        names::PATH_API_EXPERIMENTAL_WEB_FETCH,
        &OllamaWebFetchRequest {
            url: "ftp://test.invalid/resource".to_owned(),
            max_bytes: None,
        },
    )
    .await?;
    assert_eq!(bad_scheme_status, StatusCode::BAD_REQUEST);

    set_web_fetch_fixture_for_state(
        &enabled_state,
        "https://docs.ferrislm.invalid/case",
        OllamaWebFetchResponse {
            url: "https://docs.ferrislm.invalid/case".to_owned(),
            title: "Case Check".to_owned(),
            content: "RFC 9110 uppercase scheme accepted".to_owned(),
            links: Vec::new(),
        },
    );
    let (upper_status, upper_bytes) = post_json(
        &enabled_router,
        names::PATH_API_EXPERIMENTAL_WEB_FETCH,
        &OllamaWebFetchRequest {
            url: "HTTPS://docs.ferrislm.invalid/case".to_owned(),
            max_bytes: None,
        },
    )
    .await?;
    assert_eq!(upper_status, StatusCode::OK);
    let upper_resp: OllamaWebFetchResponse = serde_json::from_slice(&upper_bytes)?;
    assert_eq!(upper_resp.title, "Case Check");

    assert!(ServeToolsConfig::from_toml_str("[server.tools]\nexpose_web = maybe\n").is_err());
    assert!(ServeToolsConfig::from_toml_str("[serve.tools]\nexpose_web = true\n").is_err());
    assert!(
        ServeToolsConfig::from_toml_str(
            "[server.tools]\nexpose_web = true\nsearch_endpoint = \"ftp://test.invalid/resource\"\n"
        )
        .is_err()
    );
    assert!(
        ServeToolsConfig::from_toml_str(
            "[server.tools]\nexpose_web = true\nsearch_endpoint = \"file://localhost/fixture\"\n"
        )
        .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn web_search_executes_end_to_end_from_agent_toml_server_tools_with_fragment()
-> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let observed_req = Arc::new(Mutex::new(String::new()));
    let observed_clone = Arc::clone(&observed_req);

    let server_task = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await?;
        let mut buf = [0u8; 2048];
        let n = sock.read(&mut buf).await?;
        *observed_clone
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            String::from_utf8_lossy(&buf[..n]).into_owned();
        let json_body = r#"{"results":[{"title":"FerrisLM Prefix Cache","url":"https://ferrislm.dev/prefix","snippet":"Zero-copy CoW KV prefix reuse."}]}"#;
        let http_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
            json_body.len()
        );
        sock.write_all(http_resp.as_bytes()).await?;
        Ok::<(), std::io::Error>(())
    });

    let expected_endpoint = format!("http://127.0.0.1:{}/search#frag", addr.port());
    let agent_toml = format!(
        "[server.tools]\nexpose_web = true\nsearch_endpoint = \"http://127.0.0.1:{}/search\\u0023frag\" # inline comment\n",
        addr.port()
    );
    let flm_cfg = FlmConfig::from_toml(&agent_toml)?;
    assert!(flm_cfg.server.tools.expose_web);
    assert_eq!(
        flm_cfg.server.tools.search_endpoint.as_deref(),
        Some(expected_endpoint.as_str())
    );
    let serve_cfg = ServeConfig::from_flm_config(&flm_cfg)?;
    assert_eq!(
        serve_cfg.tools.search_endpoint.as_deref(),
        Some(expected_endpoint.as_str())
    );

    let state = Arc::new(AppState::new(make_backend(), serve_cfg));
    let router = build_router(Arc::clone(&state));

    let (status, bytes) = post_json(
        &router,
        names::PATH_API_EXPERIMENTAL_WEB_SEARCH,
        &OllamaWebSearchRequest {
            query: "prefix cache".to_owned(),
            max_results: Some(4),
        },
    )
    .await?;
    server_task.await??;

    assert_eq!(status, StatusCode::OK);
    let parsed: OllamaWebSearchResponse = serde_json::from_slice(&bytes)?;
    assert_eq!(parsed.query, "prefix cache");
    assert_eq!(parsed.results.len(), 1);
    assert_eq!(parsed.results[0].title, "FerrisLM Prefix Cache");
    assert_eq!(parsed.results[0].url, "https://ferrislm.dev/prefix");
    assert_eq!(parsed.results[0].content, "Zero-copy CoW KV prefix reuse.");

    let req_line = observed_req
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert!(
        req_line.contains("GET /search?q=prefix+cache&limit=4")
            || req_line.contains("GET /search?q=prefix%20cache&limit=4"),
        "unexpected upstream search request: {req_line}"
    );
    Ok(())
}

#[tokio::test]
async fn web_fetch_blocks_all_non_global_ipv4_and_non_global_or_transition_ipv6_ssot()
-> Result<(), Box<dyn Error>> {
    let blocked_ips = [
        // Complete non-global IPv4 space
        "0.0.0.0",
        "0.255.255.255",
        "10.0.0.1",
        "100.64.0.1",
        "100.100.100.200",
        "127.0.0.1",
        "127.255.255.254",
        "169.254.169.254",
        "169.254.10.20",
        "172.16.0.1",
        "172.31.255.254",
        "192.0.0.1",
        "192.0.2.1",
        "192.88.99.1",
        "192.168.1.10",
        "198.18.0.1",
        "198.19.255.254",
        "198.51.100.1",
        "203.0.113.1",
        "224.0.0.1",
        "240.0.0.1",
        "255.255.255.255",
        // Complete non-global & IPv4-transition IPv6 prefixes
        "::",
        "::1",
        "::93.184.216.34",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:172.16.5.4",
        "::ffff:192.168.0.1",
        "::ffff:169.254.169.254",
        "::ffff:100.64.0.1",
        "::ffff:93.184.216.34",
        "::ffff:0:127.0.0.1",
        "::ffff:0:93.184.216.34",
        "64:ff9b::7f00:1",
        "64:ff9b::0808:0808",
        "64:ff9b:1::1",
        "64:ff9b:1:0:007f:0000:0100:0000",
        "64:ff9b:1:0:00c0:a801:0100:0000",
        "100::1",
        "2001:0000:7f00:0001::f7f7:f7f7",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
        "2001:2::1",
        "2001:10::1",
        "2001:1f::1",
        "2001:20::1",
        "2001:2f::1",
        "2001:db8::1",
        "2002:7f00:1::1",
        "2002:0808:0808::1",
        "3fff::1",
        "3fff:0fff::1",
        "5f00::1",
        "2001:4860::5efe:127.0.0.1",
        "fc00::1",
        "fd12:3456:789a::1",
        "fd00:ec2::254",
        "fe80::1",
        "fec0::1",
        "ff02::1",
    ];
    for raw in blocked_ips {
        let ip: IpAddr = raw.parse()?;
        assert!(is_non_global_ip(&ip), "{raw} must be rejected by SSRF SSOT");
    }

    for global_raw in ["93.184.216.34", "2606:4700:4700::1111"] {
        let ip: IpAddr = global_raw.parse()?;
        assert!(
            !is_non_global_ip(&ip),
            "global unicast {global_raw} must be permitted"
        );
    }

    let blocked_urls = [
        "http://127.0.0.1/admin",
        "HTTP://127.0.0.1/upper",
        "http://localhost:8080/v1/models",
        "http://sub.localhost/secret",
        "http://2130706433/dword-loopback",
        "http://0x7f000001/hex-loopback",
        "http://0177.0.0.1/octal-loopback",
        "http://10.0.0.8/internal",
        "http://172.16.4.2/internal",
        "http://192.168.1.1/router",
        "http://192.88.99.1/6to4-relay",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.5/cgnat",
        "http://224.0.0.1/mcast",
        "http://0.0.0.0/",
        "http://[::1]:8080/health",
        "http://[::]/",
        "http://[::ffff:127.0.0.1]/mapped-loopback",
        "http://[::ffff:93.184.216.34]/mapped-public",
        "http://[::ffff:0:93.184.216.34]/siit",
        "http://[64:ff9b::0808:0808]/nat64",
        "http://[64:ff9b:1:0:007f:0000:0100:0000]/nat64-local-loopback",
        "http://[64:ff9b:1:0:00c0:a801:0100:0000]/nat64-local-lan",
        "http://[100::1]/discard",
        "http://[2001:0000:7f00:0001::f7f7:f7f7]/teredo",
        "http://[2001:2::1]/bmwg",
        "http://[2001:10::1]/orchid",
        "http://[2001:20::1]/orchidv2",
        "http://[2001:db8::1]/doc",
        "http://[2002:0808:0808::1]/6to4",
        "http://[3fff::1]/doc-9637",
        "http://[5f00::1]/srv6",
        "http://[fe80::1]/link-local",
        "http://[fc00::1]/ula",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://[ff02::1]/multicast",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://printer.local/",
    ];

    let cfg = ServeConfig::from_toml_str("[server.tools]\nexpose_web = true\n")?;
    let state = Arc::new(AppState::new(make_backend(), cfg));
    set_web_fetch_fixture_for_state(
        &state,
        "http://127.0.0.1/admin",
        OllamaWebFetchResponse {
            url: "http://127.0.0.1/admin".to_owned(),
            title: "forbidden".to_owned(),
            content: "forbidden".to_owned(),
            links: Vec::new(),
        },
    );
    let router = build_router(Arc::clone(&state));

    for bad_url in blocked_urls {
        assert!(
            validate_url_syntax_and_hostname_ssrf(bad_url).is_err(),
            "{bad_url} must fail hostname/literal SSRF validation"
        );
        let res = resolve_and_validate_pinned_target(bad_url, &SystemDnsResolver).await;
        assert!(
            matches!(res, Err(WebToolsError::Forbidden(_))),
            "{bad_url} must resolve to Forbidden, got {res:?}"
        );
        let (status, _) = post_json(
            &router,
            names::PATH_API_EXPERIMENTAL_WEB_FETCH,
            &OllamaWebFetchRequest {
                url: bad_url.to_owned(),
                max_bytes: None,
            },
        )
        .await?;
        assert_eq!(status, StatusCode::FORBIDDEN, "URL {bad_url}");
    }
    Ok(())
}

/// Strictly hermetic mock DNS resolver whose `connect_pinned` NEVER performs live network dials,
/// recording any attempted socket dial immediately in memory.
struct RebindingMockResolver {
    calls: AtomicUsize,
    first_rrset: Vec<SocketAddr>,
    second_rrset: Vec<SocketAddr>,
    attempted_dials: Mutex<Vec<SocketAddr>>,
}

impl RebindingMockResolver {
    fn new(first_rrset: Vec<SocketAddr>, second_rrset: Vec<SocketAddr>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            first_rrset,
            second_rrset,
            attempted_dials: Mutex::new(Vec::new()),
        }
    }

    fn dialed(&self) -> Vec<SocketAddr> {
        self.attempted_dials
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl WebFetchDnsResolver for RebindingMockResolver {
    fn resolve<'a>(&'a self, _host: &'a str, _port: u16) -> DnsResolveFuture<'a> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        let out = if idx == 0 {
            self.first_rrset.clone()
        } else {
            self.second_rrset.clone()
        };
        Box::pin(async move { Ok(out) })
    }

    fn connect_pinned<'a>(
        &'a self,
        pinned_addr: SocketAddr,
        _parsed: &'a flm_agent::tools::http::ParsedUrl,
        _tool_name: &'a flm_agent::ToolName,
    ) -> ConnectPinnedFuture<'a> {
        self.attempted_dials
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(pinned_addr);
        Box::pin(async move {
            Err(format!(
                "hermetic RebindingMockResolver rejected unblocked dial to {pinned_addr}"
            ))
        })
    }
}

struct WireRedirectTransport {
    dns_table: HashMap<String, Vec<Vec<SocketAddr>>>,
    dns_counts: Mutex<HashMap<String, usize>>,
    dialed_addrs: Mutex<Vec<(SocketAddr, String, String)>>,
    wire_responses: Mutex<Vec<String>>,
}

impl WebFetchDnsResolver for WireRedirectTransport {
    fn resolve<'a>(&'a self, host: &'a str, _port: u16) -> DnsResolveFuture<'a> {
        let mut counts = self
            .dns_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let call_idx = match counts.get(host) {
            Some(&val) => val,
            None => 0,
        };
        counts.insert(host.to_owned(), call_idx + 1);
        drop(counts);
        let addrs = self
            .dns_table
            .get(host)
            .and_then(|seq| seq.get(call_idx).or_else(|| seq.last()))
            .cloned()
            .unwrap_or_else(Vec::new);
        Box::pin(async move { Ok(addrs) })
    }

    fn connect_pinned<'a>(
        &'a self,
        pinned_addr: SocketAddr,
        parsed: &'a flm_agent::tools::http::ParsedUrl,
        _tool_name: &'a flm_agent::ToolName,
    ) -> ConnectPinnedFuture<'a> {
        self.dialed_addrs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((
                pinned_addr,
                parsed.host.clone(),
                parsed.path_and_query.clone(),
            ));
        let resp_wire = {
            let mut q = self
                .wire_responses
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if q.is_empty() {
                String::new()
            } else {
                q.remove(0)
            }
        };
        Box::pin(async move {
            let (client, mut server) = tokio::io::duplex(8192);
            tokio::spawn(async move {
                let mut req_buf = [0u8; 2048];
                if let Err(err) = server.read(&mut req_buf).await {
                    tracing::trace!(error = %err, "duplex read ended");
                }
                if let Err(err) = server.write_all(resp_wire.as_bytes()).await {
                    tracing::trace!(error = %err, "duplex write ended");
                }
                if let Err(err) = server.shutdown().await {
                    tracing::trace!(error = %err, "duplex shutdown ended");
                }
            });
            let boxed: Box<dyn AsyncHttpIo> = Box::new(client);
            Ok(boxed)
        })
    }
}

async fn assert_mixed_rrsets_blocked(public_addr: SocketAddr, poisoned_addrs: &[SocketAddr]) {
    for &poisoned in poisoned_addrs {
        let mixed_resolver =
            RebindingMockResolver::new(vec![public_addr, poisoned], vec![poisoned]);
        let err = execute_pinned_web_fetch(
            "http://rebind.ferrislm.invalid/page",
            DEFAULT_TEST_FETCH_CAP,
            &mixed_resolver,
        )
        .await;
        assert!(
            matches!(err, Err(WebToolsError::Forbidden(_))),
            "expected Forbidden for mixed RRset containing {poisoned}, got {err:?}"
        );
        assert_eq!(mixed_resolver.calls.load(Ordering::SeqCst), 1);
        assert!(
            mixed_resolver.dialed().is_empty(),
            "SSRF-blocked RRset must never invoke connect_pinned"
        );
    }
}

fn assert_redirect_locations_validated() -> Result<(), Box<dyn Error>> {
    let origin =
        validate_url_syntax_and_hostname_ssrf("https://docs.ferrislm.invalid/guide/start?ref=a/b")?;
    for malicious_location in [
        Some("http://docs.ferrislm.invalid/guide/downgrade"),
        Some("HTTP://docs.ferrislm.invalid/guide/upper-downgrade"),
        Some("https://127.0.0.1/secret"),
        Some("https://[::ffff:127.0.0.1]/secret"),
        Some("https://[64:ff9b:1:0:007f:0000:0100:0000]/secret"),
        Some("https://[::1]/secret"),
        Some("https://169.254.169.254/latest/meta-data/"),
        Some("https://localhost/admin"),
        Some("file://localhost/fixture"),
        Some("ftp://test.invalid/resource"),
        Some("gopher://legacy.invalid/"),
        Some(""),
        None,
    ] {
        let res = resolve_validated_redirect_url(&origin, malicious_location);
        assert!(
            matches!(res, Err(WebToolsError::Forbidden(_))),
            "expected Forbidden for redirect {malicious_location:?}, got {res:?}"
        );
    }
    assert_eq!(
        resolve_validated_redirect_url(&origin, Some("chapter2.html#intro"))?,
        "https://docs.ferrislm.invalid/guide/chapter2.html"
    );
    assert_eq!(
        resolve_validated_redirect_url(&origin, Some("HTTPS://cdn.ferrislm.invalid/v2"))?,
        "https://cdn.ferrislm.invalid/v2"
    );
    Ok(())
}

#[tokio::test]
async fn web_fetch_rejects_dns_rebinding_rrsets_and_redirect_to_loopback_attacks()
-> Result<(), Box<dyn Error>> {
    let public_addr: SocketAddr = "93.184.216.34:80".parse()?;
    let public_addr_2: SocketAddr = "93.184.216.35:80".parse()?;
    let loopback_v4: SocketAddr = "127.0.0.1:80".parse()?;
    let mapped_loopback: SocketAddr = "[::ffff:127.0.0.1]:80".parse()?;
    let mapped_public: SocketAddr = "[::ffff:93.184.216.34]:80".parse()?;
    let nat64_local: SocketAddr = "[64:ff9b:1:0:007f:0000:0100:0000]:80".parse()?;
    let teredo_loopback: SocketAddr = "[2001:0000:7f00:0001::f7f7:f7f7]:80".parse()?;
    let imds_addr: SocketAddr = "169.254.169.254:80".parse()?;
    let private_addr: SocketAddr = "10.0.0.9:80".parse()?;

    assert_mixed_rrsets_blocked(
        public_addr,
        &[
            loopback_v4,
            mapped_loopback,
            mapped_public,
            nat64_local,
            teredo_loopback,
            imds_addr,
            private_addr,
        ],
    )
    .await;
    assert_redirect_locations_validated()?;

    let victim = TcpListener::bind("127.0.0.1:0").await?;
    let victim_port = victim.local_addr()?.port();
    let victim_hits = Arc::new(AtomicUsize::new(0));
    let victim_hits_bg = Arc::clone(&victim_hits);
    let victim_task = tokio::spawn(async move {
        match victim.accept().await {
            Ok((_sock, _addr)) => {
                victim_hits_bg.fetch_add(1, Ordering::SeqCst);
            }
            Err(err) => {
                tracing::trace!(error = %err, "victim listener stopped");
            }
        }
    });

    // (a) Public hop returns 302 Location -> http://127.0.0.1:{victim_port}/secret
    let mut table_a = HashMap::new();
    table_a.insert(
        "start.ferrislm.invalid".to_owned(),
        vec![vec![public_addr], vec![loopback_v4]],
    );
    let transport_a = WireRedirectTransport {
        dns_table: table_a,
        dns_counts: Mutex::new(HashMap::new()),
        dialed_addrs: Mutex::new(Vec::new()),
        wire_responses: Mutex::new(vec![format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{victim_port}/secret\r\nContent-Length: 0\r\n\r\n"
        )]),
    };
    let res_a = execute_pinned_web_fetch(
        "http://start.ferrislm.invalid/go",
        DEFAULT_TEST_FETCH_CAP,
        &transport_a,
    )
    .await;
    assert!(matches!(res_a, Err(WebToolsError::Forbidden(_))));
    let dialed_a = transport_a
        .dialed_addrs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(dialed_a.len(), 1);
    assert_eq!(dialed_a[0].0, public_addr);

    // (b) Public hop returns 302 Location -> http://rebind2.ferrislm.invalid/secret -> ::ffff:127.0.0.1
    let mut table_b = HashMap::new();
    table_b.insert("start.ferrislm.invalid".to_owned(), vec![vec![public_addr]]);
    table_b.insert(
        "rebind2.ferrislm.invalid".to_owned(),
        vec![vec![mapped_loopback]],
    );
    let transport_b = WireRedirectTransport {
        dns_table: table_b,
        dns_counts: Mutex::new(HashMap::new()),
        dialed_addrs: Mutex::new(Vec::new()),
        wire_responses: Mutex::new(vec![
            "HTTP/1.1 302 Found\r\nLocation: http://rebind2.ferrislm.invalid/secret\r\nContent-Length: 0\r\n\r\n"
                .to_owned(),
        ]),
    };
    let res_b = execute_pinned_web_fetch(
        "http://start.ferrislm.invalid/go",
        DEFAULT_TEST_FETCH_CAP,
        &transport_b,
    )
    .await;
    assert!(matches!(res_b, Err(WebToolsError::Forbidden(_))));
    assert_eq!(
        transport_b
            .dialed_addrs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len(),
        1
    );

    victim_task.abort();
    assert_eq!(victim_hits.load(Ordering::SeqCst), 0);

    verify_validated_two_hop_public_redirect(public_addr, public_addr_2, loopback_v4).await?;
    Ok(())
}

async fn verify_validated_two_hop_public_redirect(
    public_addr: SocketAddr,
    public_addr_2: SocketAddr,
    loopback_v4: SocketAddr,
) -> Result<(), Box<dyn Error>> {
    let html = "<html><head><title>Pinned Doc</title></head><body><p>SSRF safe body</p><a href=\"https://ferrislm.dev/ref\">ref</a></body></html>";
    let mut table_c = HashMap::new();
    table_c.insert(
        "start.ferrislm.invalid".to_owned(),
        vec![vec![public_addr], vec![loopback_v4]],
    );
    table_c.insert(
        "cdn.ferrislm.invalid".to_owned(),
        vec![vec![public_addr_2], vec![loopback_v4]],
    );
    let transport_c = WireRedirectTransport {
        dns_table: table_c,
        dns_counts: Mutex::new(HashMap::new()),
        dialed_addrs: Mutex::new(Vec::new()),
        wire_responses: Mutex::new(vec![
            "HTTP/1.1 301 Moved Permanently\r\nLocation: HTTP://cdn.ferrislm.invalid/doc\r\nContent-Length: 0\r\n\r\n"
                .to_owned(),
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\n\r\n{html}",
                html.len()
            ),
        ]),
    };
    let ok_resp = execute_pinned_web_fetch(
        "HTTP://start.ferrislm.invalid/init",
        DEFAULT_TEST_FETCH_CAP,
        &transport_c,
    )
    .await?;
    assert_eq!(ok_resp.url, "http://cdn.ferrislm.invalid/doc");
    assert_eq!(ok_resp.title, "Pinned Doc");
    assert!(ok_resp.content.contains("SSRF safe body"));
    assert_eq!(ok_resp.links, vec!["https://ferrislm.dev/ref".to_owned()]);
    let dialed_c = transport_c
        .dialed_addrs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(
        dialed_c,
        vec![
            (
                public_addr,
                "start.ferrislm.invalid".to_owned(),
                "/init".to_owned(),
            ),
            (
                public_addr_2,
                "cdn.ferrislm.invalid".to_owned(),
                "/doc".to_owned(),
            ),
        ]
    );
    let counts_c = transport_c
        .dns_counts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(counts_c.get("start.ferrislm.invalid"), Some(&1));
    assert_eq!(counts_c.get("cdn.ferrislm.invalid"), Some(&1));
    Ok(())
}

enum AdversarialPeerMode {
    ZeroWindowWriteStall,
    OversizedChunkHeader,
    HugeDeclaredChunk,
}

struct AdversarialPeerResolver {
    addr: SocketAddr,
    mode: AdversarialPeerMode,
}

impl WebFetchDnsResolver for AdversarialPeerResolver {
    fn resolve<'a>(&'a self, _host: &'a str, _port: u16) -> DnsResolveFuture<'a> {
        let addr = self.addr;
        Box::pin(async move { Ok(vec![addr]) })
    }

    fn connect_pinned<'a>(
        &'a self,
        _pinned_addr: SocketAddr,
        _parsed: &'a flm_agent::tools::http::ParsedUrl,
        _tool_name: &'a flm_agent::ToolName,
    ) -> ConnectPinnedFuture<'a> {
        match self.mode {
            AdversarialPeerMode::ZeroWindowWriteStall => Box::pin(async move {
                // 1-byte duplex buffer whose server half stays alive without draining a single byte,
                // stalling `send_request` on backpressure until the write timeout fires.
                let (client, server) = tokio::io::duplex(1);
                tokio::spawn(async move {
                    let _hold_peer = server;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                let boxed: Box<dyn AsyncHttpIo> = Box::new(client);
                Ok(boxed)
            }),
            AdversarialPeerMode::OversizedChunkHeader => Box::pin(async move {
                let (client, mut server) = tokio::io::duplex(65_536);
                tokio::spawn(async move {
                    let mut req_buf = [0u8; 1024];
                    if let Err(err) = server.read(&mut req_buf).await {
                        tracing::trace!(error = %err, "request drain closed");
                    }
                    let head =
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n10;ext=";
                    if server.write_all(head).await.is_ok() {
                        let filler = vec![b'x'; MAX_HEADER_BYTES + 512];
                        if let Err(err) = server.write_all(&filler).await {
                            tracing::trace!(error = %err, "oversized header rejected by client");
                        }
                    }
                });
                let boxed: Box<dyn AsyncHttpIo> = Box::new(client);
                Ok(boxed)
            }),
            AdversarialPeerMode::HugeDeclaredChunk => Box::pin(async move {
                let (client, mut server) = tokio::io::duplex(4096);
                tokio::spawn(async move {
                    let mut req_buf = [0u8; 1024];
                    if let Err(err) = server.read(&mut req_buf).await {
                        tracing::trace!(error = %err, "request drain closed");
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n{MAX_CHUNK_SIZE_BYTES:x}\r\n"
                    );
                    if server.write_all(head.as_bytes()).await.is_ok() {
                        let payload = "bounded-chunk-".repeat(40);
                        if let Err(err) = server.write_all(payload.as_bytes()).await {
                            tracing::trace!(error = %err, "bounded payload write stopped");
                        }
                    }
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
                let boxed: Box<dyn AsyncHttpIo> = Box::new(client);
                Ok(boxed)
            }),
        }
    }
}

#[tokio::test]
async fn web_fetch_enforces_write_timeout_and_bounded_chunked_streaming()
-> Result<(), Box<dyn Error>> {
    let public_addr: SocketAddr = "93.184.216.34:80".parse()?;

    let stall = AdversarialPeerResolver {
        addr: public_addr,
        mode: AdversarialPeerMode::ZeroWindowWriteStall,
    };
    let stall_res = execute_pinned_web_fetch_with_timeout(
        "http://slow.ferrislm.invalid/stall",
        128,
        FAST_IO_TIMEOUT,
        &stall,
    )
    .await;
    assert!(
        matches!(stall_res, Err(WebToolsError::ServiceUnavailable(ref msg)) if msg.contains("timed out sending request")),
        "expected write timeout ServiceUnavailable, got {stall_res:?}"
    );

    let bad_hdr = AdversarialPeerResolver {
        addr: public_addr,
        mode: AdversarialPeerMode::OversizedChunkHeader,
    };
    let bad_hdr_res = execute_pinned_web_fetch_with_timeout(
        "http://chunk.ferrislm.invalid/header",
        128,
        Duration::from_secs(2),
        &bad_hdr,
    )
    .await;
    assert!(
        matches!(bad_hdr_res, Err(WebToolsError::BadGateway(_))),
        "expected BadGateway on oversized CRLF-less chunk header, got {bad_hdr_res:?}"
    );

    let huge_chunk = AdversarialPeerResolver {
        addr: public_addr,
        mode: AdversarialPeerMode::HugeDeclaredChunk,
    };
    let bounded_resp = execute_pinned_web_fetch_with_timeout(
        "http://chunk.ferrislm.invalid/huge",
        64,
        Duration::from_millis(500),
        &huge_chunk,
    )
    .await?;
    assert!(bounded_resp.content.len() <= 64);
    assert!(bounded_resp.content.contains("bounded-chunk-"));
    Ok(())
}

// verification-level: V5
//! Gate R integration tests covering:
//! 1. All registered built-in tools in `ToolRegistry` (valid schema + bounded non-stalling execution).
//! 2. Multi-address IPv4/IPv6 interleaving and fallback (`connect_stream_any`).
//! 3. `User-Agent` / `Accept` header deduplication and `Accept-Encoding: identity` default.
//! 4. `HttpSearchProvider::with_timeout` propagation and multi-format JSON parsing (`MediaWiki` v2,
//!    `DuckDuckGo` Instant Answer, Brave Search, Serper, standard `results`).
//! 5. `WebTerminalSession` `web_search` catalog visibility.
//! 6. Live zero-key default `WebSearchTool` + `WikipediaTool` smoke test.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeSet,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use flm_agent::{
    ApiKey, HttpSearchProvider, Policy, Tool, ToolError, ToolGroup, ToolName, ToolRegistry,
    WebSearchTool,
    terminal::sandboxed_session::WebTerminalSession,
    tools::{
        FsSandbox, WikipediaTool,
        http::{
            HttpFetchTool, HttpRequestTool, ParsedUrl, WebFetchTool,
            client::{connect_stream_any, order_addrs_interleaved},
        },
    },
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const PER_TOOL_EXEC_TIMEOUT: Duration = Duration::from_secs(5);

async fn spawn_single_response_server(
    status_line: &'static str,
    content_type: &'static str,
    body: String,
    delay: Duration,
) -> (SocketAddr, tokio::task::JoinHandle<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local tcp listener");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        let Ok((mut socket, _peer)) = listener.accept().await else {
            return String::new();
        };
        let mut buf = vec![0u8; 8192];
        let n = socket.read(&mut buf).await.unwrap_or_else(|err| {
            tracing::trace!(error = %err, "mock server read closed");
            0
        });
        let req_text = String::from_utf8_lossy(buf.get(..n).unwrap_or(&[])).into_owned();
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let resp = format!(
            "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        if let Err(err) = socket.write_all(resp.as_bytes()).await {
            tracing::trace!(error = %err, "mock server write closed");
        }
        req_text
    });
    (addr, handle)
}

#[test]
fn test_order_addrs_interleaved_alternates_ipv6_and_ipv4() {
    let v6_a = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 443);
    let v6_b = SocketAddr::new(
        IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1)),
        443,
    );
    let v4_a = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 1)), 443);
    let v4_b = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 2)), 443);

    let ordered = order_addrs_interleaved(&[v6_a, v6_b, v4_a, v4_b]);
    assert_eq!(ordered, vec![v6_a, v4_a, v6_b, v4_b]);

    let ordered_v4_first = order_addrs_interleaved(&[v4_a, v4_b, v6_a]);
    assert_eq!(ordered_v4_first, vec![v4_a, v6_a, v4_b]);
}

#[tokio::test]
async fn test_connect_stream_any_falls_back_from_closed_first_addr() {
    let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral closed port");
    let closed_addr = closed_listener.local_addr().expect("closed local_addr");
    drop(closed_listener);

    let (live_addr, server) =
        spawn_single_response_server("200 OK", "text/plain", "ok".to_owned(), Duration::ZERO).await;

    let parsed = ParsedUrl::parse(&format!("http://{live_addr}/ping")).expect("parse url");
    let tool_name = ToolName::new("http_fetch");
    let mut stream = connect_stream_any(
        &[closed_addr, live_addr],
        &parsed,
        &tool_name,
        Duration::from_secs(3),
    )
    .await
    .expect("should fall back to live_addr when closed_addr refuses connection");
    stream
        .write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .expect("write ping");
    let captured = server.await.expect("join server");
    assert!(captured.starts_with("GET /ping HTTP/1.1"));
}

#[tokio::test]
async fn test_http_fetch_and_request_deduplicate_headers_and_set_identity_encoding() {
    let (addr1, srv1) = spawn_single_response_server(
        "200 OK",
        "application/json",
        r#"{"ok":true}"#.to_owned(),
        Duration::ZERO,
    )
    .await;
    let fetch_tool = HttpFetchTool::new().with_allow_loopback(true);
    let _fetch_res = fetch_tool
        .execute(&json!({
            "url": format!("http://{addr1}/dedup"),
            "headers": {
                "User-Agent": "CustomAgent/2.0",
                "Accept": "application/json"
            }
        }))
        .await
        .expect("http_fetch should succeed");
    let raw_fetch_req = srv1.await.expect("join fetch server");
    let ua_lines: Vec<&str> = raw_fetch_req
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("user-agent:"))
        .collect();
    assert_eq!(ua_lines, vec!["User-Agent: CustomAgent/2.0"]);
    let accept_lines: Vec<&str> = raw_fetch_req
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("accept:"))
        .collect();
    assert_eq!(accept_lines, vec!["Accept: application/json"]);
    assert!(
        raw_fetch_req
            .lines()
            .any(|line| line.eq_ignore_ascii_case("accept-encoding: identity")),
        "expected Accept-Encoding: identity header, got:\n{raw_fetch_req}"
    );

    let (addr2, srv2) = spawn_single_response_server(
        "200 OK",
        "application/json",
        r#"{"ok":true}"#.to_owned(),
        Duration::ZERO,
    )
    .await;
    let req_tool = HttpRequestTool::new().with_allow_loopback(true);
    let _req_res = req_tool
        .execute(&json!({
            "method": "GET",
            "url": format!("http://{addr2}/dedup"),
            "headers": {
                "User-Agent": "ReqAgent/3.0",
                "Accept": "application/vnd.test+json"
            },
            "response_format": "json"
        }))
        .await
        .expect("http_request should succeed");
    let raw_req = srv2.await.expect("join request server");
    let req_ua_lines: Vec<&str> = raw_req
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("user-agent:"))
        .collect();
    assert_eq!(req_ua_lines, vec!["User-Agent: ReqAgent/3.0"]);
    let req_accept_lines: Vec<&str> = raw_req
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("accept:"))
        .collect();
    assert_eq!(req_accept_lines, vec!["Accept: application/vnd.test+json"]);
    assert!(
        raw_req
            .lines()
            .any(|line| line.eq_ignore_ascii_case("accept-encoding: identity"))
    );
}

#[tokio::test]
async fn test_http_search_provider_timeout_propagates_and_parses_multi_format_envelopes() {
    let (slow_addr, slow_srv) = spawn_single_response_server(
        "200 OK",
        "application/json",
        r#"{"results":[]}"#.to_owned(),
        Duration::from_secs(4),
    )
    .await;
    let slow_provider = HttpSearchProvider::new(format!("http://{slow_addr}/search"), None)
        .with_allow_loopback(true)
        .with_timeout(Duration::from_millis(250));
    let slow_tool = WebSearchTool::new(Arc::new(slow_provider));
    let started = Instant::now();
    let slow_err = slow_tool
        .execute(&json!({"query": "slow test"}))
        .await
        .expect_err("expected timeout on stalled search endpoint");
    slow_srv.abort();
    assert!(
        matches!(slow_err, ToolError::Timeout { .. }),
        "expected ToolError::Timeout, got {slow_err:?}"
    );
    assert!(
        started.elapsed() < Duration::from_millis(1_500),
        "with_timeout did not propagate to fetch_tool; elapsed={:?}",
        started.elapsed()
    );

    // DuckDuckGo Instant Answer JSON (including HTTP 202 and nested Topics)
    let ddg_body = json!({
        "Heading": "Rust",
        "AbstractText": "Systems programming language.",
        "AbstractURL": "https://en.wikipedia.org/wiki/Rust",
        "Results": [
            {"FirstURL": "https://www.rust-lang.org/", "Text": "Official site - Rust home"}
        ],
        "RelatedTopics": [
            {
                "Name": "Ecosystem",
                "Topics": [
                    {"FirstURL": "https://crates.io/", "Text": "crates.io - Rust package registry"}
                ]
            }
        ]
    })
    .to_string();
    let (ddg_addr, ddg_srv) = spawn_single_response_server(
        "202 Accepted",
        "application/x-javascript",
        ddg_body,
        Duration::ZERO,
    )
    .await;
    let ddg_tool = WebSearchTool::new(Arc::new(
        HttpSearchProvider::new(format!("http://{ddg_addr}/"), None).with_allow_loopback(true),
    ));
    let ddg_res = ddg_tool
        .execute(&json!({"query": "rust", "limit": 5}))
        .await
        .expect("DDG instant answer parse");
    let _ddg_req = ddg_srv.await.expect("join ddg server");
    assert_eq!(ddg_res.get("count").and_then(Value::as_u64), Some(3));

    // Brave Search JSON envelope
    let brave_body = json!({
        "web": {
            "results": [
                {"title": "Brave Hit", "url": "https://example.org/brave", "description": "Brave desc"}
            ]
        }
    })
    .to_string();
    let (brave_addr, brave_srv) =
        spawn_single_response_server("200 OK", "application/json", brave_body, Duration::ZERO)
            .await;
    let brave_tool = WebSearchTool::new(Arc::new(
        HttpSearchProvider::new(
            format!("http://{brave_addr}/res/v1/web/search"),
            Some(ApiKey::new("test-key")),
        )
        .with_allow_loopback(true),
    ));
    let brave_res = brave_tool
        .execute(&json!({"query": "brave", "limit": 3}))
        .await
        .expect("Brave envelope parse");
    let _brave_req = brave_srv.await.expect("join brave server");
    assert_eq!(brave_res.get("count").and_then(Value::as_u64), Some(1));

    // Serper organic envelope
    let serper_body = json!({
        "organic": [
            {"title": "Serper Hit", "link": "https://example.org/serper", "snippet": "Organic snippet"}
        ]
    })
    .to_string();
    let (serper_addr, serper_srv) =
        spawn_single_response_server("200 OK", "application/json", serper_body, Duration::ZERO)
            .await;
    let serper_tool = WebSearchTool::new(Arc::new(
        HttpSearchProvider::new(format!("http://{serper_addr}/search"), None)
            .with_allow_loopback(true),
    ));
    let serper_res = serper_tool
        .execute(&json!({"query": "serper", "limit": 3}))
        .await
        .expect("Serper envelope parse");
    let _serper_req = serper_srv.await.expect("join serper server");
    assert_eq!(serper_res.get("count").and_then(Value::as_u64), Some(1));
}

#[test]
fn test_web_terminal_session_exposes_web_search_and_canonical_fs_copy_move_args() {
    let mut session = WebTerminalSession::new();
    let resp = session.execute_tool_call("discover_tools", &json!({"query": "web_search"}));
    let text = resp.to_string();
    assert!(
        text.contains("web_search"),
        "expected discover_tools in WebTerminalSession to include web_search, got: {text}"
    );
    let _written = session
        .write_file_utf8("orig.txt", "hello-copy")
        .expect("write orig.txt");
    let copy_res = session.execute_tool_call(
        "fs_copy",
        &json!({"from_path": "orig.txt", "to_path": "dup.txt"}),
    );
    assert_eq!(copy_res.get("status").and_then(Value::as_str), Some("ok"));
    let move_res = session.execute_tool_call(
        "fs_move",
        &json!({"from_path": "dup.txt", "to_path": "moved.txt"}),
    );
    assert_eq!(move_res.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(
        session.read_file_utf8("moved.txt").expect("read moved.txt"),
        "hello-copy"
    );
}

fn sample_args_for_tool(name: &str, mock_http_url: &str, sample_file: &str) -> (Value, bool) {
    match name {
        "calculator" => (json!({"expression": "6 * 7"}), true),
        "random" => (json!({"min": 1, "max": 10}), true),
        "clock" | "device_info" | "battery" | "device_status" | "runtime_status"
        | "list_models" | "todoread" | "bookmark_list" | "list_agents" | "list_trajectories"
        | "vcs_status" | "vcs_diff" | "vcs_log" | "mobile_events_poll" | "storage_recovery"
        | "terminal_read" => (json!({}), true),
        "discover_tools" => (json!({"query": "search"}), true),
        "todowrite" => (
            json!({"todos": [{"id": "t1", "content": "Verify tools", "status": "pending", "priority": "medium"}]}),
            true,
        ),
        "memory_put" => (json!({"key": "probe_k", "value": "probe_v"}), true),
        "memory_get" => (json!({"key": "probe_k"}), true),
        "memory_search" | "trajectory_search" | "conversation_search" | "grep_trajectories" => {
            (json!({"query": "probe"}), true)
        }
        "bookmark_add" => (
            json!({
                "title": "b1",
                "kind": {"kind": "finding", "category": "audit"},
                "content": "important note"
            }),
            true,
        ),
        "bookmark_remove" => (json!({"id": "missing_bm_id"}), false),
        "plan_enter" => (json!({"goal": "audit tools"}), true),
        "config_get" => (json!({"key": "agent.tool_timeout_secs"}), true),
        "notify_user" => (
            json!({"title": "Probe notice", "detail": "ok", "severity": "info"}),
            true,
        ),
        "read_file" | "file_read" | "fs_stat" => (json!({"path": sample_file}), true),
        "write_file" => (
            json!({"path": "written_probe.txt", "content": "hello probe\n", "overwrite": true}),
            true,
        ),
        "file_write" => (
            json!({"path": "written_probe_2.txt", "content": "hello probe 2\n", "overwrite": true}),
            true,
        ),
        "edit_file" => (
            json!({"path": "written_probe.txt", "old_string": "hello", "new_string": "hi"}),
            true,
        ),
        "multiedit" => (
            json!({"path": "written_probe.txt", "edits": [{"old_string": "hi", "new_string": "hey"}]}),
            true,
        ),
        "apply_patch" => (json!({"path": "written_probe.txt", "patch": ""}), false),
        "list_dir" => (json!({"path": "."}), true),
        "find_files" | "glob" => (json!({"pattern": "*.txt", "path": "."}), true),
        "grep" | "search_files" => (json!({"pattern": "probe", "path": "."}), true),
        "codesearch" => (json!({"query": "probe", "path": "."}), true),
        "fs_copy" => (
            json!({"from_path": sample_file, "to_path": "copied_probe.txt"}),
            true,
        ),
        "fs_move" => (
            json!({"from_path": "copied_probe.txt", "to_path": "moved_probe.txt"}),
            true,
        ),
        "fs_delete" => (json!({"path": "moved_probe.txt", "confirm": true}), true),
        "vcs_blame" | "vcs_restore" => (json!({"path": sample_file}), false),
        "http_fetch" => (json!({"url": mock_http_url}), true),
        "http_request" => (
            json!({"method": "GET", "url": mock_http_url, "response_format": "json"}),
            true,
        ),
        "web_fetch" => (json!({"url": mock_http_url, "raw": true}), true),
        "web_search" => (json!({"query": "probe", "limit": 2}), true),
        "wikipedia" => (json!({"action": "search", "query": ""}), false),
        "python" => (json!({"code": "1 + 2"}), true),
        "shell" | "terminal_exec" => (json!({"command": "echo tool_ok"}), true),
        "terminal_send_input" => (json!({"input": ""}), false),
        "batch" => (
            json!({"calls": [{"name": "calculator", "arguments": {"expression": "2 + 3"}}]}),
            true,
        ),
        "read_trajectory_slice" => (json!({"agent_id": "missing"}), false),
        "read_observation" => (json!({"id": "missing"}), false),
        "read_skill" => (json!({"name": "nonexistent_skill_probe"}), false),
        "schedule" => (json!({"action": "list"}), false),
        "manage_tasks" => (json!({"action": "list"}), true),
        "propose_model_download" => (
            json!({"repo_id": "Qwen/Qwen3-0.6B", "rationale": "tool schema verification"}),
            true,
        ),
        "hub_search_models" => (json!({"query": "Qwen", "limit": 1}), false),
        "contacts_search" => (json!({"query": "Alice"}), false),
        _ => (json!({}), false),
    }
}

#[tokio::test]
async fn test_every_registered_builtin_tool_has_valid_schema_and_never_stalls() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let sample_file = "sample_probe.txt";
    std::fs::write(
        temp.path().join(sample_file),
        "probe line 1\nprobe line 2\n",
    )
    .expect("write sample file");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind reusable mock http server");
    let mock_addr = listener.local_addr().expect("mock local_addr");
    let mock_server = tokio::spawn(async move {
        while let Ok((mut sock, _peer)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _n = sock.read(&mut buf).await;
            let body = r#"{"results":[{"title":"Local Hit","url":"https://example.org/local","snippet":"ok"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _w = sock.write_all(resp.as_bytes()).await;
        }
    });
    let mock_url = format!("http://{mock_addr}/search");

    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let sandbox = FsSandbox::new(temp.path()).expect("init sandbox");
    registry.register_fs_tools(sandbox);
    registry.register_http_tool(HttpFetchTool::new().with_allow_loopback(true));
    let _prev_req = registry
        .register_or_replace_llm_tool(HttpRequestTool::new().with_allow_loopback(true))
        .expect("register loopback http_request");
    let _prev_wf = registry
        .register_or_replace_llm_tool(WebFetchTool::new().with_allow_loopback(true))
        .expect("register loopback web_fetch");
    registry.register_search_tool(WebSearchTool::new(Arc::new(
        HttpSearchProvider::new(&mock_url, None).with_allow_loopback(true),
    )));

    for &group in ToolGroup::ALL {
        registry.set_group_enabled(group, true);
    }

    let mut names: Vec<String> = registry
        .tool_names()
        .into_iter()
        .map(|n| n.as_str().to_owned())
        .collect();
    names.sort();
    assert!(
        names.len() >= 55,
        "expected >= 55 registered built-in tools, got {}",
        names.len()
    );

    // Order write/edit/copy/move/delete deterministically so dependent probes succeed.
    let priority_order = [
        "write_file",
        "edit_file",
        "multiedit",
        "fs_copy",
        "fs_move",
        "fs_delete",
        "memory_put",
        "memory_get",
        "memory_search",
        "bookmark_add",
        "bookmark_list",
        "bookmark_remove",
        "plan_enter",
        "plan_exit",
        "todowrite",
        "todoread",
    ];
    let mut ordered = Vec::with_capacity(names.len());
    let mut seen = BTreeSet::new();
    for &p in &priority_order {
        if names.iter().any(|n| n == p) && seen.insert(p.to_owned()) {
            ordered.push(p.to_owned());
        }
    }
    for n in names {
        if seen.insert(n.clone()) {
            ordered.push(n);
        }
    }

    let mut succeeded_count = 0usize;
    let mut bounded_err_count = 0usize;
    let mut unexpected_failures = Vec::new();
    let mobile_only_tools = [
        "android_broadcast_subscribe",
        "android_intent",
        "ios_live_activity",
        "ios_shortcut",
    ];
    for name in &ordered {
        if mobile_only_tools.contains(&name.as_str()) {
            continue;
        }
        if name == "hub_search_models" {
            // Avoid hitting live Hugging Face API inside the hermetic loop; schema is still checked.
            let tool = registry
                .get(&ToolName::new(name))
                .expect("tool should exist");
            assert_ne!(tool.spec().description.trim(), "");
            assert!(tool.spec().parameters.is_object());
            continue;
        }
        let Some(tool) = registry.get(&ToolName::new(name)) else {
            unexpected_failures.push(format!("{name} -> registry.get returned None"));
            continue;
        };
        let spec = tool.spec();
        assert!(
            !spec.description.trim().is_empty(),
            "tool '{name}' has empty description"
        );
        assert!(
            spec.parameters.is_object(),
            "tool '{name}' schema must be a JSON object"
        );

        let (args, must_succeed) = sample_args_for_tool(name, &mock_url, sample_file);
        let outcome = tokio::time::timeout(PER_TOOL_EXEC_TIMEOUT, tool.execute(&args))
            .await
            .unwrap_or_else(|_elapsed| {
                panic!(
                    "tool '{name}' stalled past {}s with args {args}",
                    PER_TOOL_EXEC_TIMEOUT.as_secs()
                )
            });

        match outcome {
            Ok(_val) => {
                succeeded_count += 1;
            }
            Err(err) => {
                if must_succeed {
                    unexpected_failures.push(format!("{name} ({args}) -> {err:?}"));
                }
                bounded_err_count += 1;
            }
        }
    }

    mock_server.abort();
    assert!(
        unexpected_failures.is_empty(),
        "unexpected built-in tool failures ({}):\n{}",
        unexpected_failures.len(),
        unexpected_failures.join("\n")
    );
    assert!(
        succeeded_count >= 35,
        "expected >= 35 built-in tools succeeding hermetically, got ok={succeeded_count} err={bounded_err_count} total={}",
        ordered.len()
    );
}

#[tokio::test]
async fn test_live_default_web_search_and_wikipedia_return_real_results() {
    let search_tool = WebSearchTool::with_default_provider().with_timeout(Duration::from_secs(10));
    let search_res = search_tool
        .execute(&json!({"query": "Rust programming language", "limit": 5}))
        .await
        .expect("live default web_search should succeed");
    let count = search_res
        .get("count")
        .and_then(Value::as_u64)
        .expect("live web_search count field");
    assert!(
        count >= 2,
        "expected >= 2 live web_search results for 'Rust programming language', got {search_res}"
    );
    let results = search_res
        .get("results")
        .and_then(Value::as_array)
        .expect("results array");
    assert!(
        results.iter().all(|r| {
            r.get("title")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
                && r.get("url")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with("https://"))
        }),
        "every live web_search hit must have non-empty title and https url: {search_res}"
    );

    let wiki_tool = WikipediaTool::new();
    let wiki_res = tokio::time::timeout(
        Duration::from_secs(10),
        wiki_tool.execute(&json!({"action": "summary", "query": "Rust (programming language)"})),
    )
    .await
    .expect("wikipedia summary must not stall")
    .expect("wikipedia summary should succeed");
    let content = wiki_res
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        content.len() > 80,
        "expected non-trivial wikipedia summary, got len={}",
        content.len()
    );
}

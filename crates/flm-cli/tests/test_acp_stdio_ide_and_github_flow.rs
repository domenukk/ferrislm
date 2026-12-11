// verification-level: V5
//! Integration tests for `L131.B.1`:
//! - `flm acp` Agent Client Protocol JSON-RPC 2.0 over `stdio` for Zed, Neovim, and `JetBrains` IDEs
//! - IDE Selection & Diagnostics Bridge (`POST /v1/flm/ide/context`, `GET /v1/flm/ide/events` SSE)
//! - `flm pr checkout <num>` and `flm github run`
#![cfg(test)]

use std::io::Cursor;

use axum::{
    Router,
    routing::{get, post},
};
use flm_cli::cmd::chat::{
    acp::{
        ACP_PROTOCOL_VERSION, AcpCliArgs, run_acp_jsonrpc_stream,
        run_acp_jsonrpc_stream_with_backend,
    },
    composer::{McpResourceAttachment, global_mcp_resource_catalog},
    pr_github::{
        GithubActionRunOptions, PrCliArgs, PrSubcommand, execute_github_action_run,
        execute_github_action_run_with_options, execute_pr_checkout,
    },
};
use flm_serve::api::ide_context::{
    IdeContextBridgeHub, IdeContextSnapshot, IdeContextUpdateRequest, IdeDiagnosticEntry,
    IdeDiagnosticSeverity, IdeSelectionRange, ROUTE_IDE_CONTEXT, ROUTE_IDE_EVENTS_SSE,
    ide_context_router_with_hub,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

#[test]
fn test_acp_stdio_jsonrpc_zed_neovim_jetbrains_protocol() {
    global_mcp_resource_catalog().upsert_resource(McpResourceAttachment {
        server: "docs".to_owned(),
        uri: "mcp://docs/SPEC.md".to_owned(),
        mime_type: "text/markdown".to_owned(),
        content: "# Architecture Spec
Use zero-copy buffers."
            .to_owned(),
    });

    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "clientInfo": { "name": "zed", "version": "0.178.0" },
                "rootUri": "workspace://ferrislm"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {
                "agent": "build",
                "client": "jetbrains",
                "cwd": "/workspace/ferrislm"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "ide/updateContext",
            "params": {
                "ide_name": "neovim",
                "active_file": "crates/flm-cli/src/main.rs",
                "cursor_line": 88,
                "selection_range": {
                    "start_line": 80,
                    "start_column": 1,
                    "end_line": 95,
                    "end_column": 12
                },
                "selected_text": "fn main() -> ExitCode {}",
                "visible_diagnostics": [
                    {
                        "file": "crates/flm-cli/src/main.rs",
                        "line": 88,
                        "column": 5,
                        "severity": "error",
                        "message": "mismatched return type",
                        "code": "E0308",
                        "source": "rust-analyzer"
                    }
                ]
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": {
                "sessionId": "acp-sess-1",
                "prompt": "Fix the diagnostic using @mcp:docs:mcp://docs/SPEC.md"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/approve",
            "params": {
                "sessionId": "acp-sess-1",
                "toolCallId": "call-edit-42",
                "decision": "always_allow_prefix"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/cancel",
            "params": {
                "sessionId": "acp-sess-1"
            }
        }),
    ];

    let input_stream = requests
        .iter()
        .map(|v| serde_json::to_string(v).expect("serialize request"))
        .collect::<Vec<_>>()
        .join(
            "
",
        )
        + "
";

    let mock_backend: std::sync::Arc<dyn flm_chat::InferenceBackend> = std::sync::Arc::new(
        flm_chat::MockBackend::new(vec!["Refactored ACP turn output".to_owned()], 8192),
    );
    let mut output_buf = Vec::new();
    let count = run_acp_jsonrpc_stream_with_backend(
        Cursor::new(input_stream.into_bytes()),
        &mut output_buf,
        &AcpCliArgs::default(),
        Some(mock_backend),
    )
    .expect("ACP stream processing must succeed");
    assert_eq!(count, 6);

    let out_text = String::from_utf8(output_buf).expect("utf8 output");
    let lines: Vec<Value> = out_text
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC line"))
        .collect();

    // 6 responses + 1 streaming `session/update` notification = 7 JSON-RPC frames
    assert_eq!(lines.len(), 7);
    assert_eq!(lines[0]["result"]["protocolVersion"], ACP_PROTOCOL_VERSION);
    assert_eq!(lines[0]["result"]["capabilities"]["streamingDiffs"], true);
    assert_eq!(
        lines[0]["result"]["capabilities"]["ideSelectionBridge"],
        true
    );
    assert_eq!(lines[1]["result"]["sessionId"], "acp-sess-1");
    assert!(
        lines[2]["result"]["chipLabel"]
            .as_str()
            .unwrap_or("")
            .contains("[Active IDE Selection: crates/flm-cli/src/main.rs:80:95 (1 diagnostics)]")
    );
    // Notification frame before response id=4
    assert_eq!(lines[3]["method"], "session/update");
    assert_eq!(
        lines[3]["params"]["update"]["sessionUpdate"],
        "agent_message_chunk"
    );
    assert_eq!(
        lines[3]["params"]["update"]["content"]["text"],
        "Refactored ACP turn output"
    );
    assert_eq!(lines[4]["id"], 4);
    assert_eq!(lines[4]["result"]["stopReason"], "end_turn");
    assert_eq!(lines[4]["result"]["mcpAttachmentsCount"], 1);
    assert!(
        lines[4]["result"]["expandedPrompt"]
            .as_str()
            .unwrap_or("")
            .contains(r#"<mcp_resource server="docs" uri="mcp://docs/SPEC.md""#)
    );
    assert_eq!(lines[5]["result"]["decision"], "always_allow_prefix");
    assert_eq!(lines[6]["result"]["cancelled"], true);
}

#[tokio::test]
async fn test_ide_selection_and_diagnostics_bridge_post_and_sse_events() {
    let hub = std::sync::Arc::new(IdeContextBridgeHub::new());
    let router = ide_context_router_with_hub(std::sync::Arc::clone(&hub));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind IDE bridge server");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, router).await {
            tracing::debug!("IDE bridge server stopped: {e}");
        }
    });

    let req_payload = IdeContextUpdateRequest {
        ide_name: "zed".to_owned(),
        workspace_root: Some("/repo".to_owned()),
        active_file: "src/engine.rs".to_owned(),
        cursor_line: 24,
        cursor_column: Some(9),
        selection_range: Some(IdeSelectionRange {
            start_line: 20,
            start_column: 1,
            end_line: 30,
            end_column: 2,
        }),
        selected_text: Some("pub fn step() {}".to_owned()),
        visible_diagnostics: vec![IdeDiagnosticEntry {
            file: "src/engine.rs".to_owned(),
            line: 24,
            column: 9,
            severity: IdeDiagnosticSeverity::Warning,
            message: "unused result".to_owned(),
            code: Some("unused_must_use".to_owned()),
            source: Some("rustc".to_owned()),
        }],
    };
    let body_json = serde_json::to_string(&req_payload).expect("serialize req");

    // 1. POST /v1/flm/ide/context
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let http_post = format!(
        "POST {ROUTE_IDE_CONTEXT} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        addr.port(),
        body_json.len(),
        body_json
    );
    stream.write_all(http_post.as_bytes()).await.expect("write");
    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes).await.expect("read");
    let resp_str = String::from_utf8_lossy(&resp_bytes);
    let (_, body) = resp_str
        .split_once("\r\n\r\n")
        .or_else(|| resp_str.split_once("\n\n"))
        .expect("http body");
    let snap: IdeContextSnapshot = serde_json::from_str(body.trim()).expect("parse snapshot");
    assert_eq!(snap.seq, 1);
    assert_eq!(
        snap.chip_label,
        "[Active IDE Selection: src/engine.rs:20:30 (1 diagnostics)]"
    );
    assert!(snap.context_markdown.contains("<active_ide_context"));

    // 2. GET /v1/flm/ide/events?max_events=1 (SSE)
    let mut sse_stream = TcpStream::connect(addr).await.expect("connect sse");
    let http_get_sse = format!(
        "GET {ROUTE_IDE_EVENTS_SSE}?max_events=1 HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
        addr.port()
    );
    sse_stream
        .write_all(http_get_sse.as_bytes())
        .await
        .expect("write sse get");
    let mut sse_bytes = Vec::new();
    sse_stream
        .read_to_end(&mut sse_bytes)
        .await
        .expect("read sse stream");
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(sse_text.contains("event: ide_context"));
    assert!(sse_text.contains("[Active IDE Selection: src/engine.rs:20:30 (1 diagnostics)]"));
}

#[tokio::test]
async fn test_pr_checkout_and_github_actions_run_workflow() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let source_repo_dir = tmp.path().join("origin-repo");
    std::fs::create_dir_all(&source_repo_dir).expect("create source repo dir");
    let run_git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&source_repo_dir)
            .args(args)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    };
    run_git(&["init", "-q"]);
    run_git(&["config", "user.email", "test@ferrislm.test"]);
    run_git(&["config", "user.name", "Test Bot"]);
    std::fs::write(source_repo_dir.join("README.md"), "# PR 42 Fixture\n").expect("write README");
    run_git(&["add", "README.md"]);
    run_git(&["commit", "-q", "-m", "PR 42 head commit"]);
    let head_sha = run_git(&["rev-parse", "HEAD"]);
    let head_sha_for_pr = head_sha.clone();
    let checks_route = format!("/repos/ferrislm/ferrislm/commits/{head_sha}/check-runs");

    let mock_gh = Router::new()
        .route(
            "/repos/ferrislm/ferrislm/pulls/42",
            get(move || {
                let sha = head_sha_for_pr.clone();
                async move {
                    axum::Json(json!({
                        "number": 42,
                        "title": "Fix KV cache page alignment",
                        "head": { "ref": "fix/kv-page-align", "sha": sha },
                        "base": { "ref": "main" }
                    }))
                }
            }),
        )
        .route(
            "/repos/ferrislm/ferrislm/pulls/42/comments",
            get(|| async {
                axum::Json(json!([
                    {
                        "user": { "login": "alice" },
                        "path": "crates/flm-engine/src/kv.rs",
                        "line": 112,
                        "body": "Ensure page size is 4096 bytes aligned."
                    }
                ]))
            }),
        )
        .route(
            &checks_route,
            get(|| async {
                axum::Json(json!({
                    "check_runs": [
                        {
                            "name": "cargo-test-linux",
                            "conclusion": "failure",
                            "output": { "summary": "assertion failed at kv.rs:112" }
                        }
                    ]
                }))
            }),
        )
        .route(
            "/repos/ferrislm/ferrislm/issues/42/comments",
            post(|body: String| async move {
                let val: Value = serde_json::from_str(&body).expect("valid comment JSON in test");
                axum::Json(json!({ "id": 9001, "body": val["body"] }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock github api");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, mock_gh).await {
            tracing::debug!("mock github stopped: {e}");
        }
    });

    let api_base = format!("http://127.0.0.1:{}", addr.port());
    let worktree_dir = tmp.path().join("pr-42-worktree");

    // 1. Execute `flm pr checkout 42`
    let pr_args = PrCliArgs {
        subcommand: Some(PrSubcommand::Checkout {
            number: 42,
            repo: "ferrislm/ferrislm".to_owned(),
            api_base: Some(api_base.clone()),
            worktree_dir: Some(worktree_dir.clone()),
            source_repo: Some(source_repo_dir.clone()),
            allow_custom_api_token: false,
        }),
        number: None,
        repo: "ferrislm/ferrislm".to_owned(),
        api_base: Some(api_base.clone()),
        worktree_dir: Some(worktree_dir.clone()),
        source_repo: Some(source_repo_dir.clone()),
        allow_custom_api_token: false,
    };
    let pr_report = execute_pr_checkout(&pr_args)
        .await
        .expect("PR checkout must succeed");
    assert_eq!(pr_report.pr_number, 42);
    assert_eq!(pr_report.title, "Fix KV cache page alignment");
    assert_eq!(pr_report.head_ref, "fix/kv-page-align");
    assert_eq!(pr_report.head_sha, head_sha);
    assert!(worktree_dir.join("README.md").is_file());
    assert_eq!(pr_report.review_comments.len(), 1);
    assert_eq!(pr_report.failing_ci_checks.len(), 1);
    assert!(pr_report.context_markdown_path.exists());
    assert!(pr_report.pre_populated_prompt.contains("cargo-test-linux"));

    // 2. Execute `flm github run`
    let event_file = tmp.path().join("github_event.json");
    std::fs::write(
        &event_file,
        serde_json::to_string(&json!({
            "repository": { "full_name": "ferrislm/ferrislm" },
            "issue": { "number": 42 },
            "comment": {
                "user": { "login": "bob" },
                "body": "/flm fix the failing kv.rs alignment assertion"
            }
        }))
        .expect("serialize event"),
    )
    .expect("write event file");

    let mock_backend: std::sync::Arc<dyn flm_chat::InferenceBackend> =
        std::sync::Arc::new(flm_chat::MockBackend::new(
            vec!["Aligned KV cache page size to 4096 bytes.".to_owned()],
            4096,
        ));
    let gh_opts = GithubActionRunOptions {
        event_path: Some(&event_file),
        event_name_override: Some("issue_comment"),
        repo_override: Some("ferrislm/ferrislm"),
        api_base_override: Some(&api_base),
        trigger: "/flm",
        allow_custom_api_token: false,
        workdir_override: Some(&worktree_dir),
    };
    let gh_report = execute_github_action_run_with_options(&gh_opts, Some(mock_backend))
        .await
        .expect("github action run must succeed");
    assert!(gh_report.triggered);
    assert_eq!(gh_report.issue_or_pr_number, 42);
    assert_eq!(gh_report.actor, "bob");
    assert_eq!(
        gh_report.extracted_instruction,
        "fix the failing kv.rs alignment assertion"
    );
    assert!(
        gh_report
            .agent_response_markdown
            .contains("Aligned KV cache page size to 4096 bytes."),
        "expected real ChatApp output, got: {}",
        gh_report.agent_response_markdown
    );
    assert!(gh_report.posted_comment);
}

#[tokio::test]
async fn test_acp_invalid_params_and_pr_github_error_diagnostics() {
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "ide/updateContext",
            "params": {
                "ide_name": "zed"
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "ping",
            "params": {}
        }),
    ];
    let input_stream = requests
        .iter()
        .map(|v| serde_json::to_string(v).expect("serialize request"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    let mut output_buf = Vec::new();
    let count = run_acp_jsonrpc_stream(
        Cursor::new(input_stream.into_bytes()),
        &mut output_buf,
        &AcpCliArgs::default(),
    )
    .expect("malformed ide/updateContext must return JSON-RPC -32602 without aborting stream");
    assert_eq!(count, 2);

    let out_text = String::from_utf8(output_buf).expect("utf8 output");
    let lines: Vec<Value> = out_text
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC line"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], 10);
    assert_eq!(lines[0]["error"]["code"], -32602);
    assert_eq!(lines[1]["id"], 11);
    assert_eq!(lines[1]["result"]["status"], "ok");

    // Verify `execute_pr_checkout` fails loudly when explicit `api_base` is unreachable
    let tmp = tempfile::tempdir().expect("tempdir");
    let dead_pr_args = PrCliArgs {
        subcommand: Some(PrSubcommand::Checkout {
            number: 99,
            repo: "ferrislm/ferrislm".to_owned(),
            api_base: Some("http://127.0.0.1:1".to_owned()),
            worktree_dir: Some(tmp.path().join("dead-pr")),
            source_repo: Some(tmp.path().to_path_buf()),
            allow_custom_api_token: false,
        }),
        number: None,
        repo: "ferrislm/ferrislm".to_owned(),
        api_base: Some("http://127.0.0.1:1".to_owned()),
        worktree_dir: Some(tmp.path().join("dead-pr")),
        source_repo: Some(tmp.path().to_path_buf()),
        allow_custom_api_token: false,
    };
    let pr_err = execute_pr_checkout(&dead_pr_args)
        .await
        .expect_err("unreachable explicit api_base must fail loudly");
    assert!(pr_err.to_string().contains("Failed fetching PR #99"));

    // Verify `execute_github_action_run` includes the missing event file path in the error
    let missing_event = tmp.path().join("nonexistent_event.json");
    let gh_err = execute_github_action_run(
        Some(&missing_event),
        Some("issue_comment"),
        Some("ferrislm/ferrislm"),
        None,
        "/flm",
    )
    .await
    .expect_err("missing event file must fail");
    assert!(gh_err.to_string().contains("nonexistent_event.json"));
}

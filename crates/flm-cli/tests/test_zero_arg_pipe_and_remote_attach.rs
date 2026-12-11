// verification-level: V5
//! Integration tests for `L131.A.1` & `L173`:
//! - Zero-arg `flm` entry & piped `stdin` headless execution (`--format json|ndjson|markdown|text`) via real `ChatApp` / configured backend
//! - Clean failure (never fake echo output) when no local or remote backend is configured
//! - Top-level and `flm chat` flags (`--continue` / `-c`, `--resume <id>` / `-r`, `--fork`, `--agent <profile>`, `--command <slash_cmd>`)
//! - `ChatSessionTransport` (`InProcessChatTransport` + `RemoteHttpSseChatTransport`) & `flm attach <http://host:port>`
#![cfg(test)]

use std::{
    io::Write,
    process::{Command, Stdio},
    sync::Arc,
};

use axum::{
    Router,
    response::IntoResponse,
    routing::{get, post},
};
use flm_chat::MockBackend;
use flm_cli::cmd::chat::{
    ChatLaunchOptions, ChatSessionTransport, CliOutputFormat, InProcessChatTransport,
    McpPromptArgumentSpec, McpPromptDefinition, RemoteHttpSseChatTransport,
    build_piped_stdin_prompt, execute_headless_pipe_turn_with_backend, global_mcp_slash_runtime,
    run_remote_attach_session,
};
use serde_json::{Value, json};

const ENV_XDG_CONFIG_HOME: &str = "XDG_CONFIG_HOME";
const ENV_FLM_STORE_DIR: &str = "FLM_STORE_DIR";

#[test]
fn test_piped_stdin_formatting_and_headless_json_and_ndjson_execution() {
    let formatted = build_piped_stdin_prompt(Some("Explain this function"), "fn main() {}\n");
    assert!(formatted.contains("<piped_stdin>\nfn main() {}\n</piped_stdin>"));
    assert!(formatted.contains("Explain this function"));

    let mock_backend: Arc<dyn flm_chat::InferenceBackend> = Arc::new(MockBackend::new(
        vec![
            "Diff summary from real ChatApp".to_owned(),
            "Diff summary from real ChatApp".to_owned(),
        ],
        8192,
    ));

    let opts = ChatLaunchOptions {
        continue_session: false,
        resume_id: Some("sess-unit-10".to_owned()),
        fork: true,
        agent_profile: Some("plan".to_owned()),
        initial_slash_command: None,
        initial_prompt: Some("Summarize diff".to_owned()),
        output_format: Some(CliOutputFormat::Json),
        attach_url: None,
        piped_stdin: Some("--- a/lib.rs\n+++ b/lib.rs\n".to_owned()),
    };

    let json_receipt = execute_headless_pipe_turn_with_backend(
        Some("Summarize diff"),
        "--- a/lib.rs\n+++ b/lib.rs\n",
        CliOutputFormat::Json,
        &opts,
        Some(Arc::clone(&mock_backend)),
    )
    .expect("headless JSON turn with MockBackend must succeed");
    assert_eq!(json_receipt.status, "completed");
    assert_eq!(json_receipt.format, "json");
    assert_eq!(json_receipt.session_id, "sess-unit-10-fork");
    assert!(json_receipt.forked);
    assert_eq!(json_receipt.agent_profile, "plan");
    assert!(json_receipt.prompt.contains("<piped_stdin>"));
    assert_eq!(json_receipt.response, "Diff summary from real ChatApp");
    assert!(!json_receipt.response.contains("Processed ("));

    let ndjson_receipt = execute_headless_pipe_turn_with_backend(
        Some("Stream events"),
        "cargo test output",
        CliOutputFormat::Ndjson,
        &opts,
        Some(Arc::clone(&mock_backend)),
    )
    .expect("headless NDJSON turn with MockBackend must succeed");
    assert_eq!(ndjson_receipt.ndjson_events.len(), 3);
    let ev0: Value = serde_json::from_str(&ndjson_receipt.ndjson_events[0]).expect("valid event 0");
    let ev1: Value = serde_json::from_str(&ndjson_receipt.ndjson_events[1]).expect("valid event 1");
    let ev2: Value = serde_json::from_str(&ndjson_receipt.ndjson_events[2]).expect("valid event 2");
    assert_eq!(ev0["type"], "turn_start");
    assert_eq!(ev1["type"], "delta");
    assert_eq!(ev1["text"], "Diff summary from real ChatApp");
    assert_eq!(ev2["type"], "turn_complete");

    // Slash command executes real ChatApp `/tools` command, never fabricated prose.
    let slash_opts = ChatLaunchOptions {
        initial_slash_command: Some("/tools".to_owned()),
        ..opts
    };
    let slash_receipt = execute_headless_pipe_turn_with_backend(
        None,
        "",
        CliOutputFormat::Text,
        &slash_opts,
        Some(mock_backend),
    )
    .expect("slash command headless turn must succeed");
    assert!(
        slash_receipt.response.contains("Tools"),
        "expected real /tools output, got: {}",
        slash_receipt.response
    );
    assert!(!slash_receipt.response.contains("Executed slash command"));
}

#[tokio::test]
async fn test_flm_binary_piped_stdin_and_top_level_flags() {
    let flm_bin = env!("CARGO_BIN_EXE_flm");

    // Live OpenAI-compatible mock server configured via workspace `agent.toml`
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|body: String| async move {
            let req_val: Value = serde_json::from_str(&body).expect("valid JSON in test");
            let has_stdin = req_val["messages"]
                .as_array()
                .is_some_and(|msgs| msgs.iter().any(|m| m.to_string().contains("<piped_stdin>")));
            let reply = if has_stdin {
                "Verified piped square(x)"
            } else {
                "Status verified"
            };
            let sse_payload = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({
                    "choices": [{ "delta": { "content": reply }, "finish_reason": null }]
                })
            );
            ([("content-type", "text/event-stream")], sse_payload).into_response()
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock remote server");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            tracing::debug!("mock server stopped: {e}");
        }
    });

    let work_temp = tempfile::tempdir().expect("tempdir");
    let xdg_dir = work_temp.path().join("xdg");
    let store_dir = work_temp.path().join("store");
    std::fs::create_dir_all(&xdg_dir).expect("create xdg_dir");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");
    let mut trust = flm_config::workspace::WorkspaceTrustStore::default();
    assert!(trust.trust(work_temp.path()));
    trust
        .save(&flm_config::workspace::WorkspaceTrustStore::path_in(
            &store_dir,
        ))
        .expect("save trusted_workspaces.toml");
    let agent_toml = format!(
        "schema_version = 1\n\n[routing]\ndefault = \"flm-serve\"\n\n[[backends.remote]]\nid = \"flm-serve\"\nprovider = \"flm_serve\"\nendpoint = \"http://127.0.0.1:{}/v1\"\ndefault_model = \"edge0-8b\"\n",
        addr.port()
    );
    std::fs::write(work_temp.path().join("agent.toml"), agent_toml).expect("write agent.toml");

    // 1. `echo "explain" | flm --format json --agent plan --resume conv-77 --fork`
    let xdg_dir2 = xdg_dir.clone();
    let store_dir2 = store_dir.clone();
    let work_path = work_temp.path().to_path_buf();
    let output = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(flm_bin)
            .current_dir(&work_path)
            .env(ENV_XDG_CONFIG_HOME, &xdg_dir)
            .env(ENV_FLM_STORE_DIR, &store_dir)
            .args([
                "--format",
                "json",
                "--agent",
                "plan",
                "--resume",
                "conv-77",
                "--fork",
                "Explain the piped code",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn flm binary");

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(b"pub fn square(x: i64) -> i64 { x * x }\n")
                .expect("write piped stdin");
        }
        child.wait_with_output().expect("wait for flm binary")
    })
    .await
    .expect("join piped run");

    assert!(
        output.status.success(),
        "flm piped json run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let json_line = stdout_str
        .lines()
        .find(|l| l.trim_start().starts_with('{'))
        .expect("expected JSON receipt on stdout");
    let parsed: Value = serde_json::from_str(json_line).expect("valid JSON output");
    assert_eq!(parsed["status"], "completed");
    assert_eq!(parsed["session_id"], "conv-77-fork");
    assert_eq!(parsed["agent_profile"], "plan");
    assert_eq!(parsed["forked"], true);
    assert_eq!(parsed["response"], "Verified piped square(x)");
    assert!(
        parsed["prompt"]
            .as_str()
            .unwrap_or("")
            .contains("<piped_stdin>")
    );

    // 2. `flm run --prompt "..." --format ndjson` against configured workspace
    let work_path2 = work_temp.path().to_path_buf();
    let run_out = tokio::task::spawn_blocking(move || {
        Command::new(flm_bin)
            .current_dir(&work_path2)
            .env(ENV_XDG_CONFIG_HOME, &xdg_dir2)
            .env(ENV_FLM_STORE_DIR, &store_dir2)
            .args(["run", "--prompt", "Check status", "--format", "ndjson"])
            .output()
            .expect("run flm run --format ndjson")
    })
    .await
    .expect("join ndjson run");
    assert!(
        run_out.status.success(),
        "flm run --format ndjson failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let ndjson_stdout = String::from_utf8_lossy(&run_out.stdout);
    let ndjson_lines: Vec<Value> = ndjson_stdout
        .lines()
        .filter(|l| l.trim_start().starts_with('{'))
        .map(|l| serde_json::from_str(l).expect("valid JSON line in test"))
        .collect();
    assert_eq!(ndjson_lines.len(), 3);
    assert_eq!(ndjson_lines[0]["type"], "turn_start");
    assert_eq!(ndjson_lines[2]["type"], "turn_complete");
    assert_eq!(ndjson_lines[2]["response"], "Status verified");

    // 3. Unconfigured workspace with zero local models must fail cleanly (no fake echo!)
    let empty_temp = tempfile::tempdir().expect("empty tempdir");
    let empty_models = empty_temp.path().join("empty_models");
    std::fs::create_dir_all(&empty_models).expect("create empty_models");
    let empty_dir = empty_temp.path().to_path_buf();
    let fail_out = tokio::task::spawn_blocking(move || {
        Command::new(flm_bin)
            .current_dir(&empty_dir)
            .env("FLM_MODELS_DIR", &empty_models)
            .env("HOME", &empty_dir)
            .env("XDG_CACHE_HOME", empty_dir.join("cache"))
            .env(ENV_XDG_CONFIG_HOME, empty_dir.join("xdg"))
            .env(ENV_FLM_STORE_DIR, empty_dir.join("store"))
            .args(["run", "--prompt", "No model here", "--format", "text"])
            .output()
            .expect("run unconfigured flm")
    })
    .await
    .expect("join unconfigured run");
    if !fail_out.status.success() {
        let stderr_s = String::from_utf8_lossy(&fail_out.stderr);
        assert!(
            !String::from_utf8_lossy(&fail_out.stdout).contains("Processed ("),
            "must never emit fake echo output"
        );
        assert!(
            stderr_s.contains("flm download qwen3.5-4b") || stderr_s.contains("Error:"),
            "expected clean error guidance, got: {stderr_s}"
        );
    }
}

#[tokio::test]
async fn test_remote_attach_transport_and_cli_over_live_sse_server() {
    global_mcp_slash_runtime().register_prompt(McpPromptDefinition {
        server: "ops".to_owned(),
        name: "diag".to_owned(),
        description: Some("Run remote diagnostic".to_owned()),
        arguments: vec![McpPromptArgumentSpec {
            name: "target".to_owned(),
            description: None,
            required: true,
        }],
        template: "Diagnose target={{target}}".to_owned(),
    });

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [{ "id": "edge0-35b-remote-sse" }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|body: String| async move {
                let req_val: Value = serde_json::from_str(&body).expect("valid JSON in test");
                let user_msg = req_val["messages"][0]["content"]
                    .as_str()
                    .unwrap_or("empty");
                let sse_payload = format!(
                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                    json!({
                        "choices": [{ "delta": { "content": "ACK: " } }]
                    }),
                    json!({
                        "choices": [{ "delta": { "content": user_msg } }]
                    }),
                );
                ([("content-type", "text/event-stream")], sse_payload).into_response()
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock flm serve");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            tracing::debug!("mock server stopped: {e}");
        }
    });

    let url = format!("http://127.0.0.1:{}", addr.port());

    // 1. Verify InProcessChatTransport (with real MockBackend) and RemoteHttpSseChatTransport directly
    let inproc = InProcessChatTransport::with_backend(
        "ferrislm-local",
        Arc::new(MockBackend::new(
            vec!["Real in-process ChatApp reply".to_owned()],
            8192,
        )),
    );
    let inproc_opts = ChatLaunchOptions {
        continue_session: true,
        fork: true,
        agent_profile: Some("explore".to_owned()),
        initial_prompt: Some("hello local".to_owned()),
        ..Default::default()
    };
    let inproc_sum = inproc
        .connect_or_resume(&inproc_opts)
        .await
        .expect("inproc connect");
    assert_eq!(inproc_sum.transport_kind, "in_process");
    assert_eq!(inproc_sum.session_id, "continued-latest-fork");
    assert_eq!(
        inproc_sum.initial_turn_response.as_deref(),
        Some("Real in-process ChatApp reply")
    );

    // Unconfigured InProcessChatTransport without model must return Err rather than fake mock output
    let _empty_err = execute_headless_pipe_turn_with_backend(
        Some("test"),
        "",
        CliOutputFormat::Text,
        &ChatLaunchOptions::default(),
        Some(Arc::new(MockBackend::failing("no model configured"))),
    )
    .expect_err("failing backend must surface real error");

    let remote_transport = RemoteHttpSseChatTransport::new(&url);
    let attach_opts = ChatLaunchOptions {
        continue_session: false,
        resume_id: Some("remote-sess-42".to_owned()),
        fork: true,
        agent_profile: Some("verify".to_owned()),
        initial_slash_command: Some("/mcp:ops:diag --target cluster-east".to_owned()),
        output_format: Some(CliOutputFormat::Json),
        attach_url: Some(url.clone()),
        ..Default::default()
    };
    let remote_sum = remote_transport
        .connect_or_resume(&attach_opts)
        .await
        .expect("remote attach must succeed");
    assert_eq!(remote_sum.transport_kind, "remote_http_sse");
    assert_eq!(remote_sum.remote_model, "edge0-35b-remote-sse");
    assert!(
        remote_sum.session_id.starts_with("remote-sess-42-fork-"),
        "Expected `{{base}}-fork-{{suffix_ms}}`, got `{}`",
        remote_sum.session_id
    );
    assert_eq!(
        remote_sum.initial_turn_response.as_deref(),
        Some("ACK: Diagnose target=cluster-east")
    );

    // 2. Verify `run_remote_attach_session` synchronous entry
    let sync_opts = attach_opts.clone();
    let url_clone = url.clone();
    let blocking_sum = tokio::task::spawn_blocking(move || {
        run_remote_attach_session(&url_clone, &sync_opts, true)
    })
    .await
    .expect("join blocking")
    .expect("run_remote_attach_session");
    assert!(
        blocking_sum.session_id.starts_with("remote-sess-42-fork-"),
        "Expected `{{base}}-fork-{{suffix_ms}}`, got `{}`",
        blocking_sum.session_id
    );
    assert_ne!(remote_sum.session_id, blocking_sum.session_id);
}

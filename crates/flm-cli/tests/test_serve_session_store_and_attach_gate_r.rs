// verification-level: V5
//! Gate R integration tests for standalone `flm serve` `TrajectoryStore` session persistence
//! (`GET|PUT /v1/flm/session`) and authenticated multi-turn `flm attach` (Bearer token from
//! `FLM_API_KEY` and `.with_api_key(...)`, `x-flm-session` header, HTTP chunked SSE streaming,
//! and multi-turn history).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::{get, post},
};
use flm_chat::{ConversationId, SessionState};
use flm_cli::cmd::chat::{
    ChatLaunchOptions, ChatSessionTransport as _, RemoteHttpSseChatTransport,
};
use futures::StreamExt as _;
use serde_json::{Value, json};
use tokio::net::TcpListener;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_standalone_flm_serve_binary_attaches_trajectory_store_for_v1_flm_session() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let home_dir = temp_dir.path().join("home");
    std::fs::create_dir_all(&home_dir).expect("create home_dir");
    let store_dir = temp_dir.path().join("store");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");

    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");

    let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("probe free port");
    let port = probe.local_addr().expect("local_addr").port();
    drop(probe);

    flm_serve::ensure_rustls_crypto_provider();
    let client = reqwest::Client::new();

    let mut child = Command::new(env!("CARGO_BIN_EXE_flm"))
        .args([
            "serve",
            model_dir.to_str().expect("utf8 path"),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--backend",
            "cpu",
            "--no-prerouter",
        ])
        .env("HOME", &home_dir)
        .env("XDG_DATA_HOME", home_dir.join("data"))
        .env("FLM_STORE_DIR", &store_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn standalone flm serve");
    let base_url = format!("http://127.0.0.1:{port}");
    let mut ready = false;
    for _ in 0..100 {
        match client.get(format!("{base_url}/health")).send().await {
            Ok(resp) if resp.status() == StatusCode::OK => {
                ready = true;
                break;
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, "waiting for standalone flm serve /health");
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    if !ready {
        let kill_res = child.kill();
        tracing::debug!(?kill_res, "killed unready flm serve");
        let output = child.wait_with_output().expect("wait output");
        panic!(
            "flm serve failed to become ready on {base_url}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let session_url = format!("{base_url}/v1/flm/session");
    let init_resp = client.get(&session_url).send().await.expect("GET initial");
    let init_status = init_resp.status();

    let state_payload = SessionState {
        active_conversation_id: Some(ConversationId::new("conv_standalone_1")),
        model_override: Some("tiny-model".to_owned()),
        ..SessionState::default()
    };
    let put_resp = client
        .put(&session_url)
        .json(&state_payload)
        .send()
        .await
        .expect("PUT session");
    let put_status = put_resp.status();

    let get_resp = client
        .get(&session_url)
        .send()
        .await
        .expect("GET persisted");
    let get_status = get_resp.status();
    let get_body = get_resp.text().await.expect("read GET body");

    if let Err(err) = child.kill() {
        tracing::debug!(error = %err, "kill flm serve");
    }
    if let Err(err) = child.wait() {
        tracing::debug!(error = %err, "wait flm serve");
    }

    assert_eq!(
        init_status,
        StatusCode::NO_CONTENT,
        "Standalone flm serve /v1/flm/session must return 204 initially instead of 501"
    );
    assert_eq!(put_status, StatusCode::NO_CONTENT);
    assert_eq!(get_status, StatusCode::OK);
    let loaded: SessionState = serde_json::from_str(&get_body).expect("parse SessionState");
    assert_eq!(
        loaded
            .active_conversation_id
            .as_ref()
            .map(ConversationId::as_str),
        Some("conv_standalone_1")
    );
}

#[tokio::test]
async fn test_authenticated_remote_attach_sends_bearer_session_header_and_multi_turn_history() {
    let observed_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let observed_session = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let observed_messages = Arc::new(Mutex::new(Vec::<Vec<Value>>::new()));

    let auth_m = Arc::clone(&observed_auth);
    let auth_c = Arc::clone(&observed_auth);
    let sess_c = Arc::clone(&observed_session);
    let msgs_c = Arc::clone(&observed_messages);

    let app = Router::new()
        .route(
            "/v1/models",
            get(move |headers: HeaderMap| {
                let auth_m = Arc::clone(&auth_m);
                async move {
                    let auth_hdr = headers
                        .get(header::AUTHORIZATION)
                        .map(|v| v.to_str().expect("utf8 auth").to_owned());
                    auth_m.lock().expect("lock auth").push(auth_hdr.clone());
                    if auth_hdr.as_deref() != Some("Bearer sk-attach-secret-99") {
                        return Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .body(Body::from("unauthorized"))
                            .expect("401");
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "object": "list",
                                "data": [{ "id": "qwen3.5-remote" }]
                            })
                            .to_string(),
                        ))
                        .expect("200")
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: String| {
                let auth_c = Arc::clone(&auth_c);
                let sess_c = Arc::clone(&sess_c);
                let msgs_c = Arc::clone(&msgs_c);
                async move {
                    let auth_hdr = headers
                        .get(header::AUTHORIZATION)
                        .map(|v| v.to_str().expect("utf8 auth").to_owned());
                    auth_c.lock().expect("lock auth").push(auth_hdr.clone());
                    if auth_hdr.as_deref() != Some("Bearer sk-attach-secret-99") {
                        return Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .body(Body::from("missing bearer token"))
                            .expect("401");
                    }
                    let sess_hdr = headers
                        .get("x-flm-session")
                        .map(|v| v.to_str().expect("utf8 session").to_owned());
                    sess_c.lock().expect("lock session").push(sess_hdr);

                    let parsed: Value = serde_json::from_str(&body).expect("parse chat body");
                    let msgs = parsed["messages"]
                        .as_array()
                        .cloned()
                        .expect("messages array");
                    let turn_num = msgs.len();
                    msgs_c.lock().expect("lock msgs").push(msgs);

                    let chunks = vec![
                        format!(
                            "data: {}\n\n",
                            json!({ "choices": [{ "delta": { "content": format!("Turn({turn_num}): ") } }] })
                        ),
                        format!(
                            "data: {}\n\n",
                            json!({ "choices": [{ "delta": { "content": "ok" } }] })
                        ),
                        "data: [DONE]\n\n".to_owned(),
                    ];
                    let stream = futures::stream::iter(chunks.into_iter().map(|s| {
                        Ok::<axum::body::Bytes, std::convert::Infallible>(axum::body::Bytes::from(s))
                    }))
                    .then(|item| async move {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        item
                    });
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .expect("chunked sse")
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "attach mock server stopped");
        }
    });

    let transport = RemoteHttpSseChatTransport::new(format!("http://{addr}"))
        .with_api_key("sk-attach-secret-99");
    let opts = ChatLaunchOptions {
        resume_id: Some("sess-attach-77".to_owned()),
        initial_prompt: Some("First question".to_owned()),
        ..ChatLaunchOptions::default()
    };

    let summary = transport
        .connect_or_resume(&opts)
        .await
        .expect("authenticated connect_or_resume must succeed");
    assert_eq!(summary.remote_model, "qwen3.5-remote");
    assert_eq!(
        summary.initial_turn_response.as_deref(),
        Some("Turn(1): ok")
    );

    let turn2 = transport
        .send_turn_and_stream("sess-attach-77", "Second follow-up")
        .await
        .expect("turn 2 must succeed");
    assert_eq!(turn2.assistant_text, "Turn(3): ok");
    assert_eq!(turn2.sse_chunks_received, 2);

    let attach_url = format!("http://{addr}");
    let cli_out = tokio::task::spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_flm"))
            .env("FLM_API_KEY", "sk-attach-secret-99")
            .args(["--json", "--resume", "sess-cli-99", "attach", &attach_url])
            .output()
            .expect("spawn flm attach with FLM_API_KEY")
    })
    .await
    .expect("join flm attach");
    assert!(
        cli_out.status.success(),
        "flm attach with FLM_API_KEY failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_stdout = String::from_utf8_lossy(&cli_out.stdout);
    assert!(
        cli_stdout.contains("qwen3.5-remote"),
        "Expected authenticated /v1/models discovery via FLM_API_KEY, got: {cli_stdout}"
    );

    let sessions = observed_session.lock().expect("sessions").clone();
    assert_eq!(
        sessions,
        vec![
            Some("sess-attach-77".to_owned()),
            Some("sess-attach-77".to_owned())
        ],
        "flm attach must send x-flm-session header on every turn"
    );
    let recorded_msgs = observed_messages.lock().expect("msgs").clone();
    assert_eq!(recorded_msgs[0].len(), 1);
    assert_eq!(recorded_msgs[1].len(), 3);
    assert_eq!(recorded_msgs[1][0]["content"], "First question");
    assert_eq!(recorded_msgs[1][1]["content"], "Turn(1): ok");
    assert_eq!(recorded_msgs[1][2]["content"], "Second follow-up");

    srv_task.abort();
}

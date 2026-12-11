// verification-level: V5
//! Wave R2-B Gate R integration tests for `flm-cli`:
//! - `P0-3` + `P1-7` + `P2-5`: `flm attach` refuses cleartext `Authorization: Bearer` to
//!   non-loopback hosts (`http://198.51.100.10:8080`), disables HTTP redirects so bearer tokens
//!   never leak on `302` redirects, includes `suffix_ms` in `--fork` session IDs without collision,
//!   and omits non-standard `"session_id"` from the JSON request body.
//! - `P1-6`: Standalone `flm serve` opens its `ChatApp` inside `<store_dir>/serve_state` so
//!   concurrent `flm chat` / `flm state export` / desktop processes can open `<store_dir>/trajectories.redb`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::{get, post},
};
use flm_cli::cmd::chat::{
    ChatLaunchOptions, ChatSessionTransport as _, RemoteHttpSseChatTransport,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p0_3_p1_7_p2_5_remote_attach_refuses_cleartext_bearer_blocks_302_redirect_and_forks_uniquely()
 {
    // 1. P0-3: Non-loopback cleartext HTTP with Bearer API key MUST be refused immediately (< 500ms)
    // before opening any TCP connection!
    let cleartext_transport = RemoteHttpSseChatTransport::new("http://198.51.100.10:8080")
        .with_api_key("sk-cleartext-secret");
    let started = Instant::now();
    let res = tokio::time::timeout(
        Duration::from_millis(800),
        cleartext_transport.connect_or_resume(&ChatLaunchOptions {
            initial_prompt: Some("ping".to_owned()),
            ..ChatLaunchOptions::default()
        }),
    )
    .await
    .expect("cleartext refusal must be synchronous/immediate, not a TCP connect timeout");
    let err_msg = res
        .expect_err("cleartext http://198.51.100.10:8080 with bearer key must fail")
        .to_string();
    assert!(
        err_msg.to_ascii_lowercase().contains("https")
            || err_msg.to_ascii_lowercase().contains("cleartext")
            || err_msg.to_ascii_lowercase().contains("insecure"),
        "Expected cleartext transport refusal error, got ({:?}): {err_msg}",
        started.elapsed()
    );

    let cli_out = tokio::task::spawn_blocking(|| {
        Command::new(env!("CARGO_BIN_EXE_flm"))
            .env("FLM_API_KEY", "sk-cli-cleartext-secret")
            .args(["attach", "http://198.51.100.10:8080"])
            .output()
            .expect("spawn flm attach cleartext")
    })
    .await
    .expect("join cli");
    assert!(
        !cli_out.status.success(),
        "CLI `flm attach http://198.51.100.10:8080` with FLM_API_KEY must exit non-zero"
    );

    // 2. P0-3: 302 redirect on /v1/chat/completions must NOT be followed or leak Authorization header!
    let evil_hits = Arc::new(AtomicUsize::new(0));
    let evil_hits_c = Arc::clone(&evil_hits);
    let evil_app = Router::new().route(
        "/steal",
        get(move |_headers: HeaderMap| {
            evil_hits_c.fetch_add(1, Ordering::SeqCst);
            async { "stolen" }
        })
        .post({
            let evil_hits_p = Arc::clone(&evil_hits);
            move |_headers: HeaderMap| {
                evil_hits_p.fetch_add(1, Ordering::SeqCst);
                async { "stolen" }
            }
        }),
    );
    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(evil_listener, evil_app).await {
            tracing::debug!(error = %err, "evil server stopped");
        }
    });

    let redirect_target = format!("http://{evil_addr}/steal");
    let redirect_app = Router::new()
        .route(
            "/v1/models",
            get({
                let loc = redirect_target.clone();
                move || {
                    let loc_c = loc.clone();
                    async move {
                        Response::builder()
                            .status(StatusCode::FOUND)
                            .header(header::LOCATION, loc_c)
                            .body(Body::empty())
                            .expect("302")
                    }
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move || {
                let loc_c = redirect_target.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::FOUND)
                        .header(header::LOCATION, loc_c)
                        .body(Body::empty())
                        .expect("302 post")
                }
            }),
        );
    let redir_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind redir");
    let redir_addr = redir_listener.local_addr().expect("redir addr");
    let redir_srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(redir_listener, redirect_app).await {
            tracing::debug!(error = %err, "redir server stopped");
        }
    });

    let redir_transport =
        RemoteHttpSseChatTransport::new(format!("http://{redir_addr}")).with_api_key("sk-no-leak");
    let redir_turn = redir_transport.send_turn_and_stream("s1", "hello").await;
    assert!(
        redir_turn.is_err(),
        "302 redirect on /v1/chat/completions must not succeed via redirect target"
    );
    assert_eq!(
        evil_hits.load(Ordering::SeqCst),
        0,
        "Redirect Policy::none() must never follow 302 redirects or leak Bearer token"
    );

    // 3. P2-5: `--fork` must include `suffix_ms` (unique across repeated forks) and JSON body must omit `session_id`!
    let observed_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let observed_sessions = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let bodies_c = Arc::clone(&observed_bodies);
    let sess_c = Arc::clone(&observed_sessions);
    let ok_app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [{ "id": "qwen3.5-local" }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: String| {
                let bodies_c = Arc::clone(&bodies_c);
                let sess_c = Arc::clone(&sess_c);
                async move {
                    let sess_hdr = headers.get("x-flm-session").and_then(|v| match v.to_str() {
                        Ok(s) => Some(s.to_owned()),
                        Err(err) => {
                            tracing::debug!(error = %err, "non-utf8 session header");
                            None
                        }
                    });
                    sess_c.lock().expect("lock sess").push(sess_hdr);
                    let parsed: Value = serde_json::from_str(&body).expect("valid json");
                    bodies_c.lock().expect("lock bodies").push(parsed);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n",
                        ))
                        .expect("sse")
                }
            }),
        );
    let ok_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ok");
    let ok_addr = ok_listener.local_addr().expect("ok addr");
    let ok_srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(ok_listener, ok_app).await {
            tracing::debug!(error = %err, "ok server stopped");
        }
    });

    let ok_transport =
        RemoteHttpSseChatTransport::new(format!("http://{ok_addr}")).with_api_key("sk-loopback-ok");
    let fork_opts = ChatLaunchOptions {
        resume_id: Some("sess-base".to_owned()),
        fork: true,
        initial_prompt: Some("hi".to_owned()),
        ..ChatLaunchOptions::default()
    };
    let summary_a = ok_transport
        .connect_or_resume(&fork_opts)
        .await
        .expect("fork A");
    let summary_b = ok_transport
        .connect_or_resume(&fork_opts)
        .await
        .expect("fork B");
    assert!(
        summary_a.session_id.starts_with("sess-base-fork-"),
        "Expected `{{base}}-fork-{{suffix_ms}}`, got `{}`",
        summary_a.session_id
    );
    assert_ne!(
        summary_a.session_id, summary_b.session_id,
        "Repeated --fork invocations must produce distinct session IDs"
    );

    let bodies = observed_bodies.lock().expect("bodies").clone();
    assert_eq!(bodies.len(), 2);
    assert!(
        bodies[0].get("session_id").is_none(),
        "Non-standard `session_id` field must be omitted from JSON request body: {}",
        bodies[0]
    );
    let sess_hdrs = observed_sessions.lock().expect("sess").clone();
    assert_eq!(sess_hdrs[0].as_deref(), Some(summary_a.session_id.as_str()));
    assert_eq!(sess_hdrs[1].as_deref(), Some(summary_b.session_id.as_str()));

    evil_srv.abort();
    redir_srv.abort();
    ok_srv.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p1_6_standalone_flm_serve_uses_dedicated_serve_state_subdir_leaving_root_trajectories_unlocked()
 {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let home_dir = temp_dir.path().join("home");
    std::fs::create_dir_all(&home_dir).expect("create home");
    let store_dir = temp_dir.path().join("store");
    std::fs::create_dir_all(&store_dir).expect("create store");

    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");

    let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("probe port");
    let port = probe.local_addr().expect("addr").port();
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
        .expect("spawn flm serve");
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
                tracing::trace!(error = %err, "waiting for flm serve /health");
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(ready, "flm serve failed to become ready on {base_url}");

    // Verify /v1/flm/session works on the running server
    let sess_resp = client
        .get(format!("{base_url}/v1/flm/session"))
        .send()
        .await
        .expect("GET /v1/flm/session");
    assert_eq!(sess_resp.status(), StatusCode::NO_CONTENT);

    // WHILE `flm serve` is running, opening root `<store_dir>/trajectories.redb` MUST succeed
    // without redb exclusive file lock contention!
    let concurrent_open = flm_cli::cmd::state_cmd::open_shared_chat_app(&store_dir).await;

    if let Err(err) = child.kill() {
        tracing::debug!(error = %err, "kill child");
    }
    if let Err(err) = child.wait() {
        tracing::debug!(error = %err, "wait child");
    }

    let (concurrent_app, _hr) = concurrent_open.expect(
        "Standalone `flm serve` must use `<store_dir>/serve_state` so root `<store_dir>/trajectories.redb` is NOT locked!",
    );
    assert!(
        store_dir.join("serve_state").is_dir(),
        "Expected `<store_dir>/serve_state` directory to be created by standalone `flm serve`"
    );
    drop(concurrent_app);
}

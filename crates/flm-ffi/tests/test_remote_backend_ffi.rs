// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for flm-ffi remote backend configuration, routing through `ChatApp`,
//! multi-step tool execution over mock axum SSE, and Redb trajectory persistence.
#![cfg(test)]

use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, header},
    response::IntoResponse,
    routing::post,
};
use flm_chat::{ChatEvent, ConversationStore, PresetId, RedbTrajectoryStore, UserInput};
use flm_ffi::{
    AppConfig, FfiBackendConfig, capabilities, get_app, init_app_with_config, reset_app,
};
use tokio::net::TcpListener;

const MOCK_BEARER_TOKEN: &str = "test-remote-token-secret";
const EXPLICIT_REMOTE_MODEL_ID: &str = "power-user-remote-model";
const TEST_NOTE_FILE: &str = "test_note.txt";
const TEST_NOTE_CONTENT: &str = "flm remote backend integration verification payload\n";
const TOOL_NAME: &str = "file_read";
const FINAL_ASSISTANT_RESPONSE: &str =
    "Successfully verified test_note.txt payload over remote backend.";

struct MockServerState {
    requests: AtomicUsize,
    seen_valid_auth: AtomicBool,
    seen_expected_model: AtomicBool,
}

#[derive(Debug, serde::Deserialize)]
struct MockChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, serde::Serialize)]
struct MockChatCompletionDelta {
    content: String,
}

#[derive(Debug, serde::Serialize)]
struct MockChatCompletionChoice {
    delta: MockChatCompletionDelta,
}

#[derive(Debug, serde::Serialize)]
struct MockChatCompletionChunk {
    choices: Vec<MockChatCompletionChoice>,
}

async fn handle_chat_completions(
    State(state): State<Arc<MockServerState>>,
    headers: HeaderMap,
    Json(payload): Json<MockChatCompletionsRequest>,
) -> impl IntoResponse {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "non-ASCII Authorization header");
                None
            }
        });

    if let Some(auth_str) = auth
        && auth_str == format!("Bearer {MOCK_BEARER_TOKEN}")
    {
        state.seen_valid_auth.store(true, Ordering::SeqCst);
    }

    if payload.model.as_deref() == Some(EXPLICIT_REMOTE_MODEL_ID) {
        state.seen_expected_model.store(true, Ordering::SeqCst);
    }

    let step = state.requests.fetch_add(1, Ordering::SeqCst);
    let delta_content = if step == 0 {
        format!(
            r#"<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"path": "{TEST_NOTE_FILE}"}}}}</tool_call>"#
        )
    } else {
        FINAL_ASSISTANT_RESPONSE.to_owned()
    };

    let frame = MockChatCompletionChunk {
        choices: vec![MockChatCompletionChoice {
            delta: MockChatCompletionDelta {
                content: delta_content,
            },
        }],
    };

    let sse_body = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::to_string(&frame).expect("frame serializes to json")
    );

    ([(header::CONTENT_TYPE, "text/event-stream")], sse_body)
}

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_remote_backend_ffi_react_tools_and_durability() -> Result<(), Box<dyn Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    reset_app();

    // 1. Start mock axum HTTP server
    let server_state = Arc::new(MockServerState {
        requests: AtomicUsize::new(0),
        seen_valid_auth: AtomicBool::new(false),
        seen_expected_model: AtomicBool::new(false),
    });

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let local_addr = listener.local_addr()?;
    let port = local_addr.port();

    let router = Router::new()
        .route("/v1/chat/completions", post(handle_chat_completions))
        .with_state(Arc::clone(&server_state));

    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::error!("mock axum server error: {err}");
        }
    });

    // 2. Prepare workspace and test note file
    let temp_dir = tempfile::tempdir()?;
    let store_dir = temp_dir.path().to_path_buf();
    let workspace_dir = store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    tokio::fs::create_dir_all(&workspace_dir).await?;
    tokio::fs::write(workspace_dir.join(TEST_NOTE_FILE), TEST_NOTE_CONTENT).await?;

    // 3. Initialize app with Remote backend config
    let cfg = AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: None,
        max_conversations: Some(10),
        snapshot_interval_turns: Some(5),
        default_preset: Some("assistant".to_owned()),
        max_turn_tokens: Some(4096),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    };

    let remote_config = FfiBackendConfig::Remote {
        url: format!("http://127.0.0.1:{port}"),
        auth_token: Some(MOCK_BEARER_TOKEN.to_owned()),
    };

    // 3a. Verify missing `default_model` fails loudly instead of silently substituting `edge0-8b`
    let missing_model_err = init_app_with_config(cfg.clone(), remote_config.clone())
        .await
        .expect_err("mount_remote_backend must fail loudly when no remote model is configured");
    assert!(
        missing_model_err.to_string().contains("default_model"),
        "expected default_model error, got: {missing_model_err}"
    );
    reset_app();

    // 3b. Configure explicit remote default_model in agent.toml and mount cleanly
    let agent_toml = format!(
        "schema_version = 1\n\n[[backends.remote]]\nid = \"remote\"\ndefault_model = \"{EXPLICIT_REMOTE_MODEL_ID}\"\n"
    );
    tokio::fs::write(store_dir.join(flm_config::CONFIG_FILE_NAME), agent_toml).await?;

    init_app_with_config(cfg, remote_config).await?;

    // Verify capabilities reports ExecutionPath::Remote
    let caps = capabilities().await?;
    assert_eq!(
        caps.execution_path,
        flm_ffi::api::dto::ExecutionPath::Remote
    );

    // 4. Create conversation and execute turn
    let app = get_app()?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput::text("Please inspect test_note.txt"),
        )
        .await?;

    let mut tool_call_seen = false;
    let mut tool_result_seen = false;
    let mut final_delta_seen = false;
    let mut done_seen = false;

    while let Some(event) = stream.next().await {
        println!("[EVENT] {event:?}");
        match event {
            ChatEvent::ToolCall { ref name, .. } if name.as_str() == TOOL_NAME => {
                tool_call_seen = true;
            }
            ChatEvent::ToolResult { ok: true, .. } => {
                tool_result_seen = true;
            }
            ChatEvent::Delta { ref text }
                if text.contains("Successfully verified test_note.txt") =>
            {
                final_delta_seen = true;
            }
            ChatEvent::Done { .. } => {
                done_seen = true;
            }
            _ => {}
        }
    }

    assert!(
        tool_call_seen,
        "file_read tool call must be observed in turn stream"
    );
    assert!(
        tool_result_seen,
        "file_read tool result must be observed in turn stream"
    );
    assert!(
        final_delta_seen,
        "final summary delta must be observed in turn stream"
    );
    assert!(done_seen, "turn must complete with Done event");

    // 5. Verify conversation active path
    let tree = app.get_conversation(&conv_id).await?;
    let path = tree.path_to_cursor();
    assert!(
        path.len() >= 2,
        "active path must contain user and assistant messages"
    );
    let last_msg = path.last().ok_or("missing assistant message")?;
    assert_eq!(last_msg.message.role, flm_agent::Role::Assistant);
    assert!(
        last_msg.content_text().contains(FINAL_ASSISTANT_RESPONSE),
        "assistant message must contain final response text"
    );

    // 6. Verify server interactions
    assert_eq!(
        server_state.requests.load(Ordering::SeqCst),
        2,
        "mock server must receive exactly 2 requests"
    );
    assert!(
        server_state.seen_valid_auth.load(Ordering::SeqCst),
        "mock server must observe Bearer token"
    );
    assert!(
        server_state.seen_expected_model.load(Ordering::SeqCst),
        "mock server must observe explicit configured model ID rather than hardcoded edge0-8b"
    );

    // 7. Verify durability in RedbTrajectoryStore
    drop(app);
    reset_app();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    let redb = RedbTrajectoryStore::open(&store_dir).await?;
    let stored_events = redb.load_events(&conv_id).await?;
    assert!(
        stored_events.iter().any(
            |r| matches!(&r.event, ChatEvent::ToolCall { name, .. } if name.as_str() == TOOL_NAME)
        ),
        "RedbTrajectoryStore must persist tool call event"
    );
    assert!(
        stored_events
            .iter()
            .any(|r| matches!(&r.event, ChatEvent::ToolResult { ok: true, .. })),
        "RedbTrajectoryStore must persist tool result event"
    );
    assert!(
        stored_events
            .iter()
            .any(|r| matches!(&r.event, ChatEvent::Done { .. })),
        "RedbTrajectoryStore must persist Done event"
    );
    drop(lock_guard);

    Ok(())
}

#[tokio::test]
async fn test_configure_backend_local_preserves_mounted_model_and_switches_back_from_remote()
-> Result<(), Box<dyn Error>> {
    let lock_guard = TEST_MUTEX.lock().await;
    reset_app();

    let temp_dir = tempfile::tempdir()?;
    let store_dir = temp_dir.path().join("store");
    tokio::fs::create_dir_all(&store_dir).await?;
    let agent_toml = format!(
        "schema_version = 1\n\n[[backends.remote]]\nid = \"remote\"\ndefault_model = \"{EXPLICIT_REMOTE_MODEL_ID}\"\n"
    );
    tokio::fs::write(store_dir.join(flm_config::CONFIG_FILE_NAME), agent_toml).await?;

    let cfg = AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: None,
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    };
    flm_ffi::api::app::init_app(cfg).await?;

    // 1. Cold-boot / zero-model store: empty or store_dir `FfiBackendConfig::Local` succeeds cleanly
    // without polluting `last_mount_error`.
    flm_ffi::api::app::configure_backend(FfiBackendConfig::Local {
        model_dir: String::new(),
    })
    .await?;
    flm_ffi::api::app::configure_backend(FfiBackendConfig::Local {
        model_dir: store_dir.to_string_lossy().into_owned(),
    })
    .await?;
    assert_eq!(
        flm_ffi::state::get_last_mount_error(),
        None,
        "routing-only configure_backend(Local) must not record a spurious tokenizer.json mount error"
    );

    // 2. Stage `flm-tiny` into an isolated temp checkpoint directory (never copying onto
    // `store_dir/models/flm-tiny`, which `init_app` symlinks to `repo_root/models/flm-tiny`!),
    // mount it, and verify `configure_backend(Local)` with `store_dir` or `""` preserves it.
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("missing workspace root")?;
    let tiny_src = repo_root.join("models").join("flm-tiny");
    let tiny_dst = temp_dir.path().join("isolated_tiny_checkpoint");
    tokio::fs::create_dir_all(&tiny_dst).await?;
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        let src = tiny_src.join(name);
        if src.exists() {
            tokio::fs::copy(&src, tiny_dst.join(name)).await?;
        }
    }

    let app = get_app()?;
    flm_ffi::mount::mount_local_model_dir(&app, tiny_dst.clone()).await?;
    assert!(
        flm_ffi::state::get_local_backend().is_some(),
        "flm-tiny must be mounted before routing rebuild check"
    );

    flm_ffi::api::app::configure_backend(FfiBackendConfig::Local {
        model_dir: store_dir.to_string_lossy().into_owned(),
    })
    .await?;
    flm_ffi::api::app::configure_backend(FfiBackendConfig::Local {
        model_dir: String::new(),
    })
    .await?;
    assert!(
        flm_ffi::state::get_local_backend().is_some(),
        "configure_backend(Local) with store_dir or empty string must preserve mounted LocalBackend"
    );
    assert_eq!(flm_ffi::state::get_last_mount_error(), None);

    // 3. Switch to `Remote` and back to `Local` via `store_dir` — must detach `ExecutionPath::Remote`.
    flm_ffi::api::app::configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18099".to_owned(),
        auth_token: Some(MOCK_BEARER_TOKEN.to_owned()),
    })
    .await?;
    assert_eq!(
        capabilities().await?.execution_path,
        flm_ffi::api::dto::ExecutionPath::Remote
    );

    flm_ffi::api::app::configure_backend(FfiBackendConfig::Local {
        model_dir: store_dir.to_string_lossy().into_owned(),
    })
    .await?;
    assert_ne!(
        capabilities().await?.execution_path,
        flm_ffi::api::dto::ExecutionPath::Remote,
        "configure_backend(Local) must detach ExecutionPath::Remote on Remote -> Local switchback"
    );

    drop(app);
    reset_app();
    drop(lock_guard);
    Ok(())
}

// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3-B Gate R verification suite for `flm-ffi` & `flm-chat` vault/advisor lifecycle (`[P1-3]`, `[P1-4]`):
//! - `vault_delete_secret` and `vault_write_secret` immediately synchronize `SubagentSupervisor`
//!   so rotated/deleted keys evict stale `Arc<RemoteHttpBackend>` instances in memory.
//! - `remove_remote_catalogue_model` invalidates `advisor_tracker` when the active advisor model
//!   is deleted so `consult_advisor` / `/advisor ask` fails loudly instead of calling a stale model.
#![cfg(test)]

use std::{
    error::Error,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
    routing::post,
};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_config::model_tiers::{KEYSTORE_VAULT_FILE_NAME, remote_model_vault_wire_key};
use flm_ffi::{
    AppConfig,
    api::{
        app::init_app,
        catalogue::{
            RemoteModelRegistrationDto, add_remote_catalogue_model, remove_remote_catalogue_model,
        },
        vault::{vault_delete_secret, vault_write_secret},
    },
    get_app, reset_app,
};

static FFI_EVICTION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const INITIAL_SUBAGENT_KEY: &str = "sk-r3b-initial-subagent-111";
const ROTATED_SUBAGENT_KEY: &str = "sk-r3b-rotated-subagent-222";
const CATALOGUE_ID: &str = "openai/gpt-4.1-mini";

#[derive(Default)]
struct KeyInspectingProvider {
    observed_auth_headers: Mutex<Vec<Option<String>>>,
    hits: AtomicUsize,
}

async fn handle_openai_inspect(
    State(state): State<Arc<KeyInspectingProvider>>,
    headers: HeaderMap,
) -> Response {
    let auth = headers.get("authorization").and_then(|v| match v.to_str() {
        Ok(s) => Some(s.to_owned()),
        Err(err) => {
            tracing::debug!(error = %err, "non-ascii authorization header in test");
            None
        }
    });
    state
        .observed_auth_headers
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(auth.clone());
    state.hits.fetch_add(1, Ordering::SeqCst);

    let Some(ref header_val) = auth else {
        return Response::builder()
            .status(StatusCode::UNAUTHORIZED)
            .body(Body::from("missing authorization header"))
            .unwrap_or_else(|err| {
                tracing::warn!(error = %err, "failed building 401 test response");
                Response::new(Body::empty())
            });
    };
    let sse = format!(
        "data: {{\"id\":\"cmpl_1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ack:{header_val}\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
    );
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Body::from(sse))
        .unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed building 200 test response");
            Response::new(Body::empty())
        })
}

#[derive(Debug)]
struct NoopWorkerBackend;

#[derive(Debug)]
struct EmptyDoneStream;

impl GenerationHandle for EmptyDoneStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async { None })
    }
    fn abort(&mut self) {}
}

impl InferenceBackend for NoopWorkerBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: BackendCaps = BackendCaps {
            supports_reasoning: false,
            supports_tools: false,
            max_context_length: TokenCount::new(8192),
            execution_path: ExecutionPath::Mock,
        };
        &CAPS
    }
    fn model_id(&self) -> &'static str {
        "local-worker-r3b"
    }
    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            let h: Box<dyn GenerationHandle> = Box::new(EmptyDoneStream);
            Ok(h)
        })
    }
}

async fn run_one_shot_on_backend(backend: &Arc<dyn InferenceBackend>) -> Result<String, String> {
    let req = GenerateRequest {
        messages: vec![flm_agent::Message::user("ping".to_owned())],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        max_tokens: Some(TokenCount::new(32)),
        session_id: None,
        priority: flm_agent::RunPriority::Interactive,
        mode: flm_agent::SessionExecutionMode::Standard,
        enable_thinking: None,
        reasoning_budget: None,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };
    let mut stream = backend.generate(req).await?;
    let mut acc = String::new();
    while let Some(ev) = stream.next_event().await {
        match ev {
            TokenEvent::Content(t) => acc.push_str(&t),
            TokenEvent::Error(e) => {
                return Err(e);
            }
            TokenEvent::Finish => break,
            _ => {}
        }
    }
    Ok(acc)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p1_3_vault_write_and_delete_evict_stale_subagent_keys_and_remove_model_clears_advisor()
-> Result<(), Box<dyn Error>> {
    let _guard = FFI_EVICTION_LOCK.lock().await;
    reset_app();

    let provider = Arc::new(KeyInspectingProvider::default());
    let router = Router::new()
        .route("/v1/chat/completions", post(handle_openai_inspect))
        .with_state(Arc::clone(&provider));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "loopback provider stopped");
        }
    });

    let store_dir = tempfile::tempdir()?;
    init_app(AppConfig {
        store_dir: store_dir.path().to_string_lossy().into_owned(),
        models_dir: Some("empty_models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(128),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    let app = get_app()?;
    app.inner()
        .backend_router
        .register_local_model_backend("local-worker-r3b", Arc::new(NoopWorkerBackend));

    let added_id = add_remote_catalogue_model(RemoteModelRegistrationDto {
        preset: "openai".to_owned(),
        endpoint_url: format!("http://{addr}/v1/chat/completions"),
        remote_model_id: "gpt-4.1-mini".to_owned(),
        display_name: Some("R3B Cloud Mini".to_owned()),
        api_key: Some(INITIAL_SUBAGENT_KEY.to_owned()),
        context_window: Some(128_000),
        supports_vision: Some(true),
        supports_audio: None,
        supports_video: None,
        supports_tools: Some(true),
        supports_thinking: Some(false),
        assign_active_tier: Some("small_cloud".to_owned()),
        use_case_tags: vec!["coding".to_owned()],
    })
    .await?;
    assert_eq!(added_id, CATALOGUE_ID);

    let sup = &app.inner().execution_context.subagent_supervisor;
    let initial_backend = sup
        .resolve_backend_for_model(CATALOGUE_ID)
        .0
        .ok_or("expected configured subagent backend for openai/gpt-4.1-mini")?;
    let first_reply = run_one_shot_on_backend(&initial_backend).await?;
    assert!(
        first_reply.contains(INITIAL_SUBAGENT_KEY),
        "initial subagent call should carry INITIAL_SUBAGENT_KEY, got: {first_reply}"
    );

    // 1. Rotate key via `vault_write_secret` -> `SubagentSupervisor` must immediately pick up ROTATED_SUBAGENT_KEY!
    let vault_path = store_dir
        .path()
        .join(KEYSTORE_VAULT_FILE_NAME)
        .to_string_lossy()
        .into_owned();
    let wire_key = remote_model_vault_wire_key(CATALOGUE_ID);
    vault_write_secret(
        vault_path.clone(),
        wire_key.clone(),
        ROTATED_SUBAGENT_KEY.to_owned(),
        None,
    )?;

    let rotated_backend = sup
        .resolve_backend_for_model(CATALOGUE_ID)
        .0
        .ok_or("expected subagent backend after rotation")?;
    let rotated_reply = run_one_shot_on_backend(&rotated_backend).await?;
    assert!(
        rotated_reply.contains(ROTATED_SUBAGENT_KEY)
            && !rotated_reply.contains(INITIAL_SUBAGENT_KEY),
        "after vault_write_secret rotation, SubagentSupervisor must send ROTATED_SUBAGENT_KEY (not stale key), got: {rotated_reply}"
    );

    // 2. Delete key via `vault_delete_secret` -> `SubagentSupervisor` must IMMEDIATELY evict ROTATED_SUBAGENT_KEY!
    let was_deleted = vault_delete_secret(vault_path, wire_key, None)?;
    assert!(was_deleted);

    if let Some(after_delete_backend) = sup.resolve_backend_for_model(CATALOGUE_ID).0 {
        let deleted_res = run_one_shot_on_backend(&after_delete_backend).await;
        assert!(
            deleted_res.is_err(),
            "subagent call after vault_delete_secret must fail 401 without sending deleted key, got: {deleted_res:?}"
        );
    }
    let last_observed_auth = provider
        .observed_auth_headers
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .last()
        .cloned()
        .unwrap_or(None);
    assert_eq!(
        last_observed_auth, None,
        "after vault_delete_secret, outbound request must NOT carry stale Authorization header!"
    );

    // 3. Configure `/advisor openai/gpt-4.1-mini`, then call `remove_remote_catalogue_model` ->
    //    advisor must be invalidated so `/advisor ask` fails loudly!
    let conv_id = app.create(flm_chat::types::PresetId::assistant()).await?;
    let _set_adv = app
        .execute_slash_command(&conv_id, &format!("/advisor {CATALOGUE_ID}"))
        .await?;
    assert_eq!(
        app.inner()
            .execution_context
            .advisor_tracker
            .advisor_model()
            .as_deref(),
        Some(CATALOGUE_ID)
    );

    let removed = remove_remote_catalogue_model(CATALOGUE_ID.to_owned()).await?;
    assert!(removed);

    let ask_after_remove = app
        .execute_slash_command(
            &conv_id,
            "/advisor ask Should fail because model was deleted",
        )
        .await;
    assert!(
        ask_after_remove.is_err(),
        "after remove_remote_catalogue_model, /advisor ask must fail instead of calling deleted model, got: {ask_after_remove:?}"
    );

    srv.abort();
    reset_app();
    Ok(())
}

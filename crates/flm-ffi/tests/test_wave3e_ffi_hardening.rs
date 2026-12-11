// verification-level: V5
//! Wave 3E FFI security, lifecycle, remote config projection, and vault tests (`[S-01]`, `[S-04]`, `[D-08]`).
#![cfg(test)]

use std::{
    error::Error,
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    extract::State,
    http::{HeaderMap, header},
    response::IntoResponse,
    routing::post,
};
use flm_chat::{ChatError, ChatEvent, PresetId, UserInput};
use flm_ffi::{
    AppConfig, FfiBackendConfig, JNI_WAKEUP_ERROR, JNI_WAKEUP_NO_ARMED_TASKS,
    Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks,
    RemoteModelRegistrationDto, add_remote_catalogue_model,
    api::{
        app::{configure_backend, init_app, normalize_remote_url, shutdown_app},
        config::{
            config_apply, config_snapshot_dto, patch_autoresume, patch_default_backend,
            patch_raw_toml, patch_remote_default_model, patch_remote_endpoint,
            patch_remote_provider,
        },
        terminal::{active_terminal_session_count, terminal_open},
        vault::{
            vault_decrypt_secret, vault_delete_secret, vault_encrypt_secret,
            vault_list_ciphertexts, vault_read_secret, vault_write_secret,
        },
    },
    extract_jni_or_c_store_dir, flm_ffi_clean_text_for_speech, flm_ffi_last_hardware_probe_ptr,
    flm_ffi_probe_hardware, flm_ffi_vad_process_pcm16, flm_ffi_vad_reset, get_app,
    names::{MAX_VAULT_FILE_BYTES, MAX_VAULT_WIRE_KEY_BYTES},
    remove_remote_catalogue_model, reset_app,
    state::tracked_thread_store_entry_counts,
};
use tokio::net::TcpListener;

static WAVE3E_TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_s04_thread_store_eviction_vad_reset_and_terminal_cleanup()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();
    assert_eq!(tracked_thread_store_entry_counts(), (0, 0));
    assert_eq!(active_terminal_session_count(), 0);

    // 1. Spawn short-lived OS threads touching per-thread C-ABI text buffers and VAD state
    let mut handles = Vec::with_capacity(8);
    for idx in 0..8_u8 {
        handles.push(std::thread::spawn(move || {
            let probe_len = flm_ffi_probe_hardware();
            assert!(probe_len > 0);
            let msg = format!("Hello **world** {idx}");
            // SAFETY: `msg.as_ptr()` is valid for `msg.len()` bytes during this call.
            let speech_len = unsafe { flm_ffi_clean_text_for_speech(msg.as_ptr(), msg.len()) };
            assert!(speech_len > 0);
            let pcm = [0_u8; 320];
            // SAFETY: `pcm.as_ptr()` is valid for `pcm.len()` bytes during this call.
            let vad_len =
                unsafe { flm_ffi_vad_process_pcm16(pcm.as_ptr(), pcm.len(), 16_000, 10, 0) };
            assert!(vad_len > 0);
        }));
    }
    for h in handles {
        h.join()
            .map_err(|payload| format!("worker thread panicked: {payload:?}"))?;
    }

    assert_eq!(
        tracked_thread_store_entry_counts(),
        (0, 0),
        "exited threads must deterministically evict all per-thread buffer and VAD entries"
    );

    // 1b. Verify calling thread's TLS Arc<[u8]> anchor prevents cross-thread LRU eviction or
    // `reset_app()` (`clear_all_thread_stores()`) from causing UAF or OOB read past 0-byte `.rodata`
    let main_probe_len = flm_ffi_probe_hardware();
    assert!(main_probe_len > 2);
    let main_ptr_before = flm_ffi_last_hardware_probe_ptr();
    // SAFETY: `main_ptr_before` points to `main_probe_len` UTF-8 bytes anchored in this thread's TLS.
    let expected_bytes = unsafe { std::slice::from_raw_parts(main_ptr_before, main_probe_len) };
    let expected_json = std::str::from_utf8(expected_bytes)?.to_owned();

    let mut churn_handles = Vec::with_capacity(72);
    for churn_idx in 0..72_u8 {
        churn_handles.push(std::thread::spawn(move || {
            let len = flm_ffi_probe_hardware();
            assert!(len > usize::from(churn_idx == u8::MAX));
        }));
    }
    for h in churn_handles {
        h.join()
            .map_err(|payload| format!("churn worker panicked: {payload:?}"))?;
    }
    reset_app();
    assert_eq!(tracked_thread_store_entry_counts(), (0, 0));

    let main_ptr_after = flm_ffi_last_hardware_probe_ptr();
    assert_eq!(
        main_ptr_before, main_ptr_after,
        "calling thread TLS anchor must preserve the exact Arc<[u8]> allocation across global clears"
    );
    // SAFETY: `main_ptr_after` remains anchored in this thread's `THREAD_LOCAL_BUFFERS` slot.
    let observed_after_clear =
        unsafe { std::str::from_utf8(std::slice::from_raw_parts(main_ptr_after, main_probe_len)) }?;
    assert_eq!(observed_after_clear, expected_json);

    // 2. Verify flm_ffi_vad_reset evicts the current thread's VAD state and metrics buffer
    let pcm = [0_u8; 320];
    // SAFETY: `pcm.as_ptr()` is valid for `pcm.len()` bytes during this call.
    let vad_len = unsafe { flm_ffi_vad_process_pcm16(pcm.as_ptr(), pcm.len(), 16_000, 10, 0) };
    assert!(vad_len > 0);
    assert_eq!(tracked_thread_store_entry_counts().1, 1);
    flm_ffi_vad_reset();
    assert_eq!(tracked_thread_store_entry_counts(), (0, 0));

    // 3. Verify TERMINAL_SESSIONS is cleared on both shutdown_app() and reset_app()
    let temp = tempfile::tempdir()?;
    let cfg = AppConfig {
        store_dir: temp.path().to_string_lossy().into_owned(),
        models_dir: None,
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(512),
        max_attachment_bytes: None,
        auto_title: Some(false),
    };
    init_app(cfg.clone()).await?;
    let t1 = terminal_open("sh".to_owned())?;
    assert_ne!(t1, "");
    assert_eq!(active_terminal_session_count(), 1);
    shutdown_app().await?;
    assert_eq!(active_terminal_session_count(), 0);

    init_app(cfg).await?;
    let t2 = terminal_open("python".to_owned())?;
    assert_ne!(t2, "");
    assert_eq!(active_terminal_session_count(), 1);
    reset_app();
    assert_eq!(active_terminal_session_count(), 0);
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_s04_jni_wakeup_bridge_c_string_and_sentinel_codes() -> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();

    // Null store_dir returns JNI_WAKEUP_ERROR (-2)
    // SAFETY: Null pointers are explicitly handled before dereferencing.
    let err_code = unsafe {
        Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(err_code, JNI_WAKEUP_ERROR);

    // Empty and whitespace-only C store_dir strings are rejected
    for blank in ["", "   \t\n "] {
        let c_blank = std::ffi::CString::new(blank)?;
        // SAFETY: `env` is null and `c_blank.as_ptr()` is a valid NUL-terminated C string.
        let extracted_blank = unsafe {
            extract_jni_or_c_store_dir(
                std::ptr::null_mut(),
                c_blank.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
            )
        };
        assert!(extracted_blank.is_none());
        // SAFETY: `env` is null and `c_blank.as_ptr()` is a valid NUL-terminated C string.
        let blank_code = unsafe {
            Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                c_blank.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
            )
        };
        assert_eq!(blank_code, JNI_WAKEUP_ERROR);
    }

    let temp = tempfile::tempdir()?;
    let c_store = std::ffi::CString::new(temp.path().to_string_lossy().into_owned())?;
    // SAFETY: `env` is null and `c_store.as_ptr()` is a valid NUL-terminated C string.
    let extracted = unsafe {
        extract_jni_or_c_store_dir(
            std::ptr::null_mut(),
            c_store.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
        )
    };
    assert_eq!(
        extracted.as_deref(),
        Some(temp.path().to_string_lossy().as_ref())
    );

    // Executing headless wakeup with 0 armed tasks returns JNI_WAKEUP_NO_ARMED_TASKS (-1)
    // SAFETY: `env` is null and `c_store.as_ptr()` is a valid NUL-terminated C string.
    let no_tasks_code = unsafe {
        Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            c_store.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
        )
    };
    assert_eq!(no_tasks_code, JNI_WAKEUP_NO_ARMED_TASKS);
    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_c1_c2_remote_url_normalization_projection_and_catalogue_removal()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();

    // 1. Gemini, Anthropic, and Azure OpenAI URLs preserve query strings and fragments cleanly
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com"),
        "https://generativelanguage.googleapis.com/v1beta"
    );
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com/"),
        "https://generativelanguage.googleapis.com/v1beta"
    );
    assert_eq!(
        normalize_remote_url("HTTPS://GenerativeLanguage.GoogleAPIs.com/?key=abc"),
        "https://generativelanguage.googleapis.com/v1beta?key=abc"
    );
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com/v1beta/"),
        "https://generativelanguage.googleapis.com/v1beta"
    );
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com/v1alpha"),
        "https://generativelanguage.googleapis.com/v1alpha"
    );
    assert_eq!(
        normalize_remote_url("https://sub.generativelanguage.googleapis.com"),
        "https://sub.generativelanguage.googleapis.com/v1/chat/completions"
    );
    assert_eq!(normalize_remote_url("https://"), "");
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com@evil.com"),
        ""
    );
    assert_eq!(
        normalize_remote_url("https://generativelanguage.googleapis.com.:8443/?key=abc#frag"),
        "https://generativelanguage.googleapis.com:8443/v1beta?key=abc#frag"
    );
    assert_eq!(
        normalize_remote_url("https://api.anthropic.com/v1/messages/"),
        "https://api.anthropic.com/v1/messages"
    );
    assert_eq!(
        normalize_remote_url("https://api.anthropic.com"),
        "https://api.anthropic.com/v1/messages"
    );
    assert_eq!(
        normalize_remote_url("https://api.anthropic.com/v1/messages?beta=true"),
        "https://api.anthropic.com/v1/messages?beta=true"
    );
    assert_eq!(
        normalize_remote_url("https://api.anthropic.com/?beta=true"),
        "https://api.anthropic.com/v1/messages?beta=true"
    );
    assert_eq!(
        normalize_remote_url(
            "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
        ),
        "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
    );
    assert_eq!(
        normalize_remote_url("https://my-resource.openai.azure.com/openai/?api-version=2024-10-21"),
        "https://my-resource.openai.azure.com/openai/chat/completions?api-version=2024-10-21"
    );
    assert_eq!(
        normalize_remote_url("http://127.0.0.1:8080"),
        "http://127.0.0.1:8080/v1/chat/completions"
    );
    assert_eq!(
        normalize_remote_url("http://127.0.0.1:8080/v1/#section"),
        "http://127.0.0.1:8080/v1/chat/completions#section"
    );

    // 2. Initialize app and verify ConfigPatch::RemoteProvider + RemoteDefaultModel + ConfigOverviewDto projection
    let temp = tempfile::tempdir()?;
    init_app(AppConfig {
        store_dir: temp.path().to_string_lossy().into_owned(),
        models_dir: Some("empty_models".to_owned()),
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(512),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    let initial_dto = config_snapshot_dto()?;
    assert!(initial_dto.remote_default_model.is_none());
    assert!(initial_dto.remote_provider.is_none());
    assert_eq!(initial_dto.remote_models.len(), 0);

    assert!(patch_autoresume("remote_provider:gemini".to_owned()).is_err());
    assert!(patch_autoresume("remote_default_model:gemini-2.5-pro".to_owned()).is_err());

    assert!(
        config_apply(patch_remote_provider(Some("openai".to_owned())))
            .await
            .is_err()
    );
    let snap1 = config_apply(flm_chat::ConfigPatch::Batch(vec![
        patch_remote_provider(Some("openai".to_owned())),
        patch_remote_default_model(Some("gpt-4.1".to_owned())),
    ]))
    .await?;
    assert!(snap1.toml_text.contains("gpt-4.1"));
    let snap1b = config_apply(patch_remote_provider(Some("gemini".to_owned()))).await?;
    assert!(snap1b.toml_text.contains("gemini"));
    let snap2 = config_apply(patch_remote_endpoint(
        "https://generativelanguage.googleapis.com/v1beta".to_owned(),
    ))
    .await?;
    assert!(
        snap2
            .toml_text
            .contains("generativelanguage.googleapis.com")
    );
    let snap3 = config_apply(patch_remote_default_model(Some(
        "gemini-2.5-pro".to_owned(),
    )))
    .await?;
    assert!(snap3.toml_text.contains("gemini-2.5-pro"));

    let projected = config_snapshot_dto()?;
    assert_eq!(projected.remote_provider.as_deref(), Some("gemini"));
    assert_eq!(
        projected.remote_default_model.as_deref(),
        Some("gemini-2.5-pro")
    );
    assert_eq!(
        projected.remote_resolved_endpoint.as_deref(),
        Some("https://generativelanguage.googleapis.com/v1beta")
    );

    // 3. Register and remove `[[model_tiers.remote_models]]` entry via FFI
    let added_id = add_remote_catalogue_model(RemoteModelRegistrationDto {
        preset: "anthropic".to_owned(),
        endpoint_url: "https://api.anthropic.com/v1/messages".to_owned(),
        remote_model_id: "claude-sonnet-4-5".to_owned(),
        display_name: Some("Claude Sonnet".to_owned()),
        api_key: Some("env:ANTHROPIC_API_KEY".to_owned()),
        context_window: Some(200_000),
        supports_vision: Some(true),
        supports_audio: Some(false),
        supports_video: Some(false),
        supports_tools: Some(true),
        supports_thinking: Some(true),
        assign_active_tier: Some("large_cloud".to_owned()),
        use_case_tags: vec!["coding".to_owned()],
    })
    .await?;
    assert_eq!(added_id, "anthropic/claude-sonnet-4-5");

    let with_model = config_snapshot_dto()?;
    assert_eq!(with_model.remote_models.len(), 1);
    assert_eq!(with_model.remote_models[0].id, added_id);
    assert_eq!(
        with_model.remote_models[0].remote_model_id,
        "claude-sonnet-4-5"
    );
    assert_eq!(with_model.remote_models[0].context_window, Some(200_000));

    let removed = remove_remote_catalogue_model(added_id.clone()).await?;
    assert!(removed);
    let removed_again = remove_remote_catalogue_model(added_id).await?;
    assert!(!removed_again);
    let after_remove = config_snapshot_dto()?;
    assert_eq!(after_remove.remote_models.len(), 0);

    reset_app();
    drop(lock_guard);
    Ok(())
}

struct OriginIsolationProbeState {
    requests: AtomicUsize,
    saw_any_credential_header: AtomicBool,
}

#[derive(Debug, serde::Serialize)]
struct ProbeDelta {
    content: &'static str,
}

#[derive(Debug, serde::Serialize)]
struct ProbeChoice {
    delta: ProbeDelta,
}

#[derive(Debug, serde::Serialize)]
struct ProbeChunk {
    choices: Vec<ProbeChoice>,
}

async fn handle_origin_isolation_probe(
    State(state): State<Arc<OriginIsolationProbeState>>,
    headers: HeaderMap,
) -> impl IntoResponse {
    state.requests.fetch_add(1, Ordering::SeqCst);
    if headers.contains_key(header::AUTHORIZATION)
        || headers.contains_key("x-api-key")
        || headers.contains_key("x-goog-api-key")
    {
        state
            .saw_any_credential_header
            .store(true, Ordering::SeqCst);
    }
    let chunk = ProbeChunk {
        choices: vec![ProbeChoice {
            delta: ProbeDelta {
                content: "unauthenticated cross-origin ok",
            },
        }],
    };
    let body = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::to_string(&chunk).expect("serialize ProbeChunk")
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

#[tokio::test]
async fn test_wave3e_remote_selector_precedence_cleartext_rejection_and_cross_origin_isolation()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();

    let temp = tempfile::tempdir()?;
    init_app(AppConfig {
        store_dir: temp.path().to_string_lossy().into_owned(),
        models_dir: Some("empty_models".to_owned()),
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(512),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    // 1. Unified selector order: routing.default (!= "local") -> "remote" -> first()
    let multi_remote_toml = "\
schema_version = 1

[routing]
default = \"corp\"

[[backends.remote]]
id = \"alpha\"
provider = \"openai\"
endpoint = \"https://alpha.example.com/v1/chat/completions\"
default_model = \"alpha-model\"

[[backends.remote]]
id = \"remote\"
provider = \"openai\"
endpoint = \"https://api.openai.com/v1/chat/completions\"
api_key = \"sk-openai-primary-secret\"
default_model = \"gpt-5\"

[[backends.remote]]
id = \"corp\"
provider = \"anthropic\"
endpoint = \"https://corp.example.com/v1/messages\"
api_key = \"sk-ant-corp-secret\"
default_model = \"claude-corp\"
";
    config_apply(patch_raw_toml(multi_remote_toml.to_owned())).await?;
    let dto_corp = config_snapshot_dto()?;
    assert_eq!(
        dto_corp.remote_default_model.as_deref(),
        Some("claude-corp")
    );
    assert_eq!(dto_corp.remote_provider.as_deref(), Some("anthropic"));

    config_apply(patch_default_backend("local".to_owned())).await?;
    let dto_implicit = config_snapshot_dto()?;
    assert_eq!(dto_implicit.remote_default_model.as_deref(), Some("gpt-5"));
    assert_eq!(dto_implicit.remote_provider.as_deref(), Some("openai"));

    let first_only_toml = "\
schema_version = 1

[routing]
default = \"local\"

[[backends.remote]]
id = \"alpha\"
provider = \"openai\"
endpoint = \"https://alpha.example.com/v1/chat/completions\"
default_model = \"alpha-model\"
";
    config_apply(patch_raw_toml(first_only_toml.to_owned())).await?;
    let dto_first = config_snapshot_dto()?;
    assert_eq!(
        dto_first.remote_default_model.as_deref(),
        Some("alpha-model")
    );

    // 2. Eager URL scheme & non-loopback cleartext HTTP credential rejection inside mount_remote_backend
    config_apply(patch_raw_toml(multi_remote_toml.to_owned())).await?;
    let cleartext_err = configure_backend(FfiBackendConfig::Remote {
        url: "http://remote-llm.example.com/v1/chat/completions".to_owned(),
        auth_token: Some("sk-secret-over-http".to_owned()),
    })
    .await
    .expect_err("non-loopback cleartext http:// with credentials must fail eagerly at mount");
    assert!(matches!(cleartext_err, ChatError::InvalidArgument { .. }));

    let scheme_err = configure_backend(FfiBackendConfig::Remote {
        url: "ftp://remote-llm.example.com/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await
    .expect_err("unsupported scheme must fail eagerly at mount");
    assert!(matches!(scheme_err, ChatError::InvalidArgument { .. }));

    let userinfo_err = configure_backend(FfiBackendConfig::Remote {
        url: "https://token:secret@remote-llm.example.com/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await
    .expect_err("embedded userinfo must fail eagerly at mount");
    assert!(matches!(userinfo_err, ChatError::InvalidArgument { .. }));

    // 3. Cross-origin URL override clears inherited api_key, api_key_ref, and provider
    let probe_state = Arc::new(OriginIsolationProbeState {
        requests: AtomicUsize::new(0),
        saw_any_credential_header: AtomicBool::new(false),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let router = Router::new()
        .route("/v1/chat/completions", post(handle_origin_isolation_probe))
        .with_state(Arc::clone(&probe_state));
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::error!("origin isolation mock server error: {err}");
        }
    });

    configure_backend(FfiBackendConfig::Remote {
        url: format!("http://127.0.0.1:{port}"),
        auth_token: None,
    })
    .await?;

    let app = get_app()?;
    let conv_id = app.create(PresetId::assistant()).await?;
    let mut stream = app.send(conv_id, UserInput::text("Hello")).await?;
    let mut saw_done = false;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            saw_done = true;
        }
    }
    assert!(saw_done, "cross-origin unauthenticated turn must complete");
    assert!(probe_state.requests.load(Ordering::SeqCst) >= 1);
    assert!(
        !probe_state.saw_any_credential_header.load(Ordering::SeqCst),
        "cross-origin URL override without explicit auth_token must never leak inherited API keys"
    );

    drop(app);
    reset_app();
    drop(lock_guard);
    Ok(())
}

#[test]
fn test_s01_authenticated_rust_vault_roundtrip_and_tamper_rejection() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let vault_path = temp.path().join("keystore_vault.enc");
    let vault_str = vault_path.to_string_lossy().into_owned();
    let key = vec![0xA5_u8; 32];

    let env1 = vault_encrypt_secret(
        key.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        "sk-secret-alpha".to_owned(),
    )?;
    let env2 = vault_encrypt_secret(
        key.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        "sk-secret-alpha".to_owned(),
    )?;
    assert!(env1.starts_with(b"E0ENC"));
    assert_ne!(env1, env2);
    assert_eq!(
        vault_decrypt_secret(
            key.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            env1.clone()
        )?,
        "sk-secret-alpha"
    );

    let mut flipped_env = env1.clone();
    if let Some(last_byte) = flipped_env.last_mut() {
        *last_byte ^= 0x01;
    }
    let bitflip_err = vault_decrypt_secret(
        key.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        flipped_env,
    )
    .expect_err("1-bit tag tamper must fail AES-256-GCM authentication");
    assert!(matches!(bitflip_err, ChatError::DecryptionFailed { .. }));

    let swapped_err = vault_decrypt_secret(key, "flm_secure_hf_bearer_token".to_owned(), env1)
        .expect_err("cross-key envelope swap must fail AEAD verification");
    assert!(matches!(swapped_err, ChatError::DecryptionFailed { .. }));

    vault_write_secret(
        vault_str.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        "sk-persisted-token".to_owned(),
        None,
    )?;
    let first_listed = vault_list_ciphertexts(vault_str.clone(), None)?;
    assert_eq!(first_listed.len(), 1);
    assert!(first_listed[0].ciphertext.starts_with(b"E0ENC"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let vault_mode = std::fs::metadata(&vault_path)?.permissions().mode() & 0o777;
        let key_mode = std::fs::metadata(temp.path().join("keystore_vault.enc.key"))?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(vault_mode, 0o600, "vault file must enforce 0600 mode");
        assert_eq!(key_mode, 0o600, "vault keyfile must enforce 0600 mode");
    }

    // Overwriting the same secret must produce a fresh CSPRNG ciphertext
    vault_write_secret(
        vault_str.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        "sk-persisted-token".to_owned(),
        None,
    )?;
    let second_listed = vault_list_ciphertexts(vault_str.clone(), None)?;
    assert_eq!(second_listed.len(), 1);
    assert_ne!(
        first_listed[0].ciphertext, second_listed[0].ciphertext,
        "writing identical secret twice must generate distinct AES-256-GCM ciphertexts"
    );

    assert_eq!(
        vault_read_secret(
            vault_str.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            None
        )?
        .as_deref(),
        Some("sk-persisted-token")
    );
    assert!(vault_delete_secret(
        vault_str.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        None
    )?);
    assert!(
        vault_read_secret(
            vault_str.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            None
        )?
        .is_none()
    );

    // On-disk byte tamper on the outer encrypted container must fail AEAD authentication
    let mut disk_bytes = std::fs::read(&vault_path)?;
    if let Some(last) = disk_bytes.last_mut() {
        *last ^= 0x80;
    }
    std::fs::write(&vault_path, &disk_bytes)?;
    let disk_tamper_err =
        vault_read_secret(vault_str, "flm_secure_api_bearer_token".to_owned(), None)
            .expect_err("tampered on-disk vault container must fail AES-256-GCM verification");
    assert!(matches!(
        disk_tamper_err,
        ChatError::DecryptionFailed { .. }
    ));
    Ok(())
}

#[test]
fn test_s01_vault_hardening_zero_key_traversal_and_link_rejection() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;

    // 1. All-zero 32-byte keys rejected with ChatError::InvalidKey across all entrypoints & keyfiles
    let zero_key = vec![0_u8; 32];
    let zero_enc_err = vault_encrypt_secret(
        zero_key.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        "secret".to_owned(),
    )
    .expect_err("all-zero 32-byte key must be rejected");
    assert!(matches!(zero_enc_err, ChatError::InvalidKey { .. }));

    let zero_dec_err = vault_decrypt_secret(
        zero_key.clone(),
        "flm_secure_api_bearer_token".to_owned(),
        vec![0_u8; 64],
    )
    .expect_err("all-zero 32-byte key must be rejected on decrypt");
    assert!(matches!(zero_dec_err, ChatError::InvalidKey { .. }));

    let zero_vault_str = temp
        .path()
        .join("zero_custom.enc")
        .to_string_lossy()
        .into_owned();
    let zero_write_err = vault_write_secret(
        zero_vault_str,
        "flm_secure_api_bearer_token".to_owned(),
        "secret".to_owned(),
        Some(zero_key.clone()),
    )
    .expect_err("all-zero custom_master_key must be rejected");
    assert!(matches!(zero_write_err, ChatError::InvalidKey { .. }));

    let zero_disk_vault = temp.path().join("zero_disk.enc");
    std::fs::write(temp.path().join("zero_disk.enc.key"), &zero_key)?;
    let zero_disk_err = vault_write_secret(
        zero_disk_vault.to_string_lossy().into_owned(),
        "k".to_owned(),
        "v".to_owned(),
        None,
    )
    .expect_err("all-zero .key file on disk must be rejected");
    assert!(matches!(zero_disk_err, ChatError::InvalidKey { .. }));

    // 2. ParentDir (`..`) path traversal and oversized wire_key (> 1024 bytes) rejected
    for bad_path in [
        "../escape_vault.enc".to_owned(),
        format!("{}/../escape_vault.enc", temp.path().display()),
    ] {
        let path_err = vault_write_secret(bad_path.clone(), "k".to_owned(), "v".to_owned(), None)
            .expect_err("parent-dir '..' in vault_path must be rejected");
        assert!(matches!(path_err, ChatError::InvalidArgument { .. }));
        let read_err = vault_read_secret(bad_path, "k".to_owned(), None)
            .expect_err("parent-dir '..' in vault_path must be rejected on read");
        assert!(matches!(read_err, ChatError::InvalidArgument { .. }));
    }

    let max_ok_wire_key = "k".repeat(MAX_VAULT_WIRE_KEY_BYTES);
    let too_long_wire_key = "k".repeat(MAX_VAULT_WIRE_KEY_BYTES + 1);
    let non_zero_key = vec![0x5A_u8; 32];
    let ok_ct = vault_encrypt_secret(non_zero_key.clone(), max_ok_wire_key, "ok".to_owned())?;
    assert!(!ok_ct.is_empty(), "1024-byte wire_key must be permitted");
    let wire_key_err = vault_encrypt_secret(non_zero_key, too_long_wire_key, "no".to_owned())
        .expect_err("1025-byte wire_key must be rejected");
    assert!(matches!(wire_key_err, ChatError::InvalidArgument { .. }));

    // 3. Symlink `.key`, symlink vault, and hardlink `.key` rejected on Unix
    #[cfg(unix)]
    {
        let real_secret_target = temp.path().join("decoy_target.bin");
        std::fs::write(&real_secret_target, [0x33_u8; 32])?;

        let sym_key_vault = temp.path().join("sym_key_vault.enc");
        std::os::unix::fs::symlink(
            &real_secret_target,
            temp.path().join("sym_key_vault.enc.key"),
        )?;
        let sym_key_str = sym_key_vault.to_string_lossy().into_owned();
        let sym_key_write_err =
            vault_write_secret(sym_key_str.clone(), "k".to_owned(), "v".to_owned(), None)
                .expect_err("symlink .key must be rejected on write");
        assert!(matches!(
            sym_key_write_err,
            ChatError::InvalidArgument { .. }
        ));
        let sym_key_read_err = vault_read_secret(sym_key_str, "k".to_owned(), None)
            .expect_err("symlink .key must be rejected on read");
        assert!(matches!(
            sym_key_read_err,
            ChatError::InvalidArgument { .. }
        ));

        let sym_vault = temp.path().join("sym_vault.enc");
        std::os::unix::fs::symlink(&real_secret_target, &sym_vault)?;
        let sym_vault_str = sym_vault.to_string_lossy().into_owned();
        let sym_vault_write_err =
            vault_write_secret(sym_vault_str.clone(), "k".to_owned(), "v".to_owned(), None)
                .expect_err("symlink vault file must be rejected on write");
        assert!(matches!(
            sym_vault_write_err,
            ChatError::InvalidArgument { .. }
        ));
        let sym_vault_read_err = vault_read_secret(sym_vault_str.clone(), "k".to_owned(), None)
            .expect_err("symlink vault file must be rejected on read");
        assert!(matches!(
            sym_vault_read_err,
            ChatError::InvalidArgument { .. }
        ));
        let sym_vault_list_err = vault_list_ciphertexts(sym_vault_str, None)
            .expect_err("symlink vault file must be rejected on list");
        assert!(matches!(
            sym_vault_list_err,
            ChatError::InvalidArgument { .. }
        ));

        let hard_vault = temp.path().join("hard_key_vault.enc");
        let hard_vault_str = hard_vault.to_string_lossy().into_owned();
        vault_write_secret(
            hard_vault_str.clone(),
            "k1".to_owned(),
            "v1".to_owned(),
            None,
        )?;
        let hard_key_link = temp.path().join("hard_key_alias.bin");
        std::fs::hard_link(temp.path().join("hard_key_vault.enc.key"), &hard_key_link)?;
        let hardlink_read_err = vault_read_secret(hard_vault_str.clone(), "k1".to_owned(), None)
            .expect_err("hardlinked .key (nlink == 2) must be rejected on read");
        assert!(matches!(
            hardlink_read_err,
            ChatError::InvalidArgument { .. }
        ));
        let hardlink_write_err =
            vault_write_secret(hard_vault_str, "k2".to_owned(), "v2".to_owned(), None)
                .expect_err("hardlinked .key (nlink == 2) must be rejected on write");
        assert!(matches!(
            hardlink_write_err,
            ChatError::InvalidArgument { .. }
        ));
    }

    Ok(())
}

#[test]
fn test_s01_vault_hardening_oversize_and_concurrent_writes() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;

    // 1. Oversized `.key` (33 bytes) and oversized vault (> 16 MiB) rejected
    let big_key_vault = temp.path().join("big_key.enc");
    std::fs::write(temp.path().join("big_key.enc.key"), [0x77_u8; 33])?;
    let big_key_err = vault_write_secret(
        big_key_vault.to_string_lossy().into_owned(),
        "k".to_owned(),
        "v".to_owned(),
        None,
    )
    .expect_err("oversized 33-byte .key must be rejected");
    assert!(matches!(big_key_err, ChatError::InvalidArgument { .. }));

    let big_vault = temp.path().join("big_vault.enc");
    let big_vault_str = big_vault.to_string_lossy().into_owned();
    vault_write_secret(
        big_vault_str.clone(),
        "seed".to_owned(),
        "ok".to_owned(),
        None,
    )?;
    let sparse_file = std::fs::OpenOptions::new().write(true).open(&big_vault)?;
    sparse_file.set_len(MAX_VAULT_FILE_BYTES + 1)?;
    drop(sparse_file);
    let oversize_read_err = vault_read_secret(big_vault_str.clone(), "seed".to_owned(), None)
        .expect_err("oversized vault (> 16 MiB) must be rejected on read");
    assert!(matches!(
        oversize_read_err,
        ChatError::InvalidArgument { .. }
    ));
    let oversize_list_err = vault_list_ciphertexts(big_vault_str, None)
        .expect_err("oversized vault (> 16 MiB) must be rejected on list");
    assert!(matches!(
        oversize_list_err,
        ChatError::InvalidArgument { .. }
    ));

    // 2. Concurrent cold-start `vault_write_secret` preserves every key under one `.key` file
    let conc_dir = temp.path().join("concurrent");
    std::fs::create_dir_all(&conc_dir)?;
    let conc_vault = conc_dir.join("shared_vault.enc");
    let conc_vault_str = conc_vault.to_string_lossy().into_owned();
    let thread_count = 16_usize;
    let barrier = Arc::new(Barrier::new(thread_count));
    let mut writers = Vec::with_capacity(thread_count);
    for idx in 0..thread_count {
        let path_clone = conc_vault_str.clone();
        let bar_clone = Arc::clone(&barrier);
        writers.push(std::thread::spawn(move || -> Result<(), ChatError> {
            bar_clone.wait();
            vault_write_secret(
                path_clone,
                format!("concurrent_key_{idx}"),
                format!("secret_payload_{idx}"),
                None,
            )
        }));
    }
    for handle in writers {
        handle
            .join()
            .map_err(|p| format!("concurrent writer panicked: {p:?}"))??;
    }

    let persisted_entries = vault_list_ciphertexts(conc_vault_str.clone(), None)?;
    assert_eq!(
        persisted_entries.len(),
        thread_count,
        "serialized vault file lock must prevent read-modify-write lost updates and first-boot keygen races"
    );
    for idx in 0..thread_count {
        let val = vault_read_secret(
            conc_vault_str.clone(),
            format!("concurrent_key_{idx}"),
            None,
        )?;
        assert_eq!(
            val.as_deref(),
            Some(format!("secret_payload_{idx}").as_str())
        );
    }
    for dir_entry in std::fs::read_dir(&conc_dir)? {
        let entry = dir_entry?;
        let entry_path = entry.path();
        assert!(
            !entry_path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")),
            "no leftover temporary file may remain after atomic vault writes: {}",
            entry_path.display()
        );
    }

    Ok(())
}

fn stage_tiny_model_in_store(
    store_dir: &std::path::Path,
) -> Result<std::path::PathBuf, Box<dyn Error>> {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing repo root")?;
    let tiny_src = repo_root.join("models").join("flm-tiny");
    let tiny_dst = store_dir.join("models").join("flm-tiny");
    std::fs::create_dir_all(&tiny_dst)?;
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        let src = tiny_src.join(name);
        if src.exists() {
            std::fs::copy(&src, tiny_dst.join(name))?;
        }
    }
    Ok(tiny_dst)
}

#[tokio::test]
async fn test_p1_background_local_automount_never_clobbers_remote_execution_or_routing()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();
    flm_ffi::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store");
    let tiny_dst = stage_tiny_model_in_store(&store_dir)?;

    // Seed agent.toml with remote routing BEFORE init_app so eager startup auto-mount would race
    std::fs::write(
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        r#"schema_version = 1

[routing]
default = "remote"

[[backends.remote]]
id = "remote"
provider = "openai"
endpoint = "http://127.0.0.1:18089/v1/chat/completions"
default_model = "remote-test-model"
"#,
    )?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    // Calling capabilities() and waiting briefly must NOT trigger background local auto-mount when routing.default == "remote"
    let _caps_before = flm_ffi::api::caps::capabilities().await?;
    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    assert!(
        flm_ffi::state::get_local_backend().is_none(),
        "eager startup or capabilities() must not auto-mount local weights when routing.default is remote"
    );

    // Mount active Remote backend and set default preset to `flm-tiny` (simulating prior local selection before switching to Remote)
    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    let app = get_app()?;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );
    app.set_default_preset_model("flm-tiny").await;

    // Plain user turn without `/model` or `model_override` must NOT clobber ExecutionPath::Remote
    flm_ffi::mount::ensure_target_model_mounted(&app, None, Some(&UserInput::text("hello remote")))
        .await;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote,
        "ensure_target_model_mounted must preserve ExecutionPath::Remote when input does not explicitly override to a local model"
    );
    assert!(
        flm_ffi::state::get_local_backend().is_none(),
        "local backend must remain unmounted while ExecutionPath::Remote is active"
    );

    // Direct background auto-mount call while ExecutionPath::Remote is active must also be a clean no-op
    flm_ffi::mount::ensure_ready_model_mounted(&app).await;
    flm_ffi::mount::mount_local_model_dir_with_origin(
        &app,
        tiny_dst,
        flm_ffi::mount::LocalMountOrigin::BackgroundAuto,
    )
    .await?;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );
    assert!(flm_ffi::state::get_local_backend().is_none());

    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_p1_2_routing_classification_and_automount_abort_cleanup()
-> Result<(), Box<dyn Error>> {
    let lock_guard = WAVE3E_TEST_MUTEX.lock().await;
    reset_app();
    flm_ffi::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(true, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_gate_r");
    let tiny_dst = stage_tiny_model_in_store(&store_dir)?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(10),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;
    let app = get_app()?;

    config_apply(patch_raw_toml(
        "schema_version = 1\n\n[[backends.remote]]\nid = \"corp-gw\"\nprovider = \"openai\"\nendpoint = \"http://127.0.0.1:18089/v1/chat/completions\"\ndefault_model = \"corp-model\"\n"
            .to_owned(),
    ))
    .await?;

    for non_remote in "local,LOCAL,auto,AUTO,webgpu_browser,tier:tiny,tier:small,tier:medium,tier:large,tier:xlarge,flm-tiny,edge0-8b,os/android-gemini-nano"
        .split(',')
        .chain(std::iter::once(""))
    {
        config_apply(patch_default_backend(non_remote.to_owned())).await?;
        assert!(
            !flm_ffi::mount::is_remote_execution_or_routing_active(&app),
            "routing.default = `{non_remote}` must NOT be classified as remote"
        );
    }

    for remote_sel in "remote,REMOTE,cloud:openai/gpt-5,CLOUD:gemini/gemini-2.5-pro,tier:small_cloud,tier:cloud_small,tier:large_cloud,tier:cloud_large,corp-gw".split(',') {
        config_apply(patch_default_backend(remote_sel.to_owned())).await?;
        assert!(
            flm_ffi::mount::is_remote_execution_or_routing_active(&app),
            "routing.default = `{remote_sel}` MUST be classified as remote"
        );
    }

    // Deterministically race BackgroundAuto mid-load: flip routing.default -> "remote" on InitializingDevice
    config_apply(patch_default_backend("local".to_owned())).await?;
    flm_ffi::mount::clear_live_inference_phases();
    drop(flm_ffi::mount::drain_operation_progress_events());
    let mut prog_rx = flm_ffi::mount::subscribe_operation_progress_events();
    let bg_handle = tokio::spawn({
        let app_bg = Arc::clone(&app);
        let dir_bg = tiny_dst.clone();
        async move {
            flm_ffi::mount::mount_local_model_dir_with_origin(
                &app_bg,
                dir_bg,
                flm_ffi::mount::LocalMountOrigin::BackgroundAuto,
            )
            .await
        }
    });
    while let Ok(ev) = prog_rx.recv().await {
        if ev.stage == flm_chat::OperationStage::InitializingDevice {
            config_apply(patch_default_backend("remote".to_owned())).await?;
            break;
        }
    }
    bg_handle.await??;
    assert!(flm_ffi::state::get_local_backend().is_none());
    let mount_events = flm_ffi::mount::drain_operation_progress_events();
    assert_eq!(
        mount_events.last().map(|e| &e.stage),
        Some(&flm_chat::OperationStage::Cancelled)
    );
    assert_eq!(flm_ffi::mount::recent_live_inference_phases().len(), 0);

    // Mount local checkpoint explicitly, then verify mount_remote_backend cleanly tears down LOCAL_BACKEND.
    config_apply(patch_default_backend("local".to_owned())).await?;
    flm_ffi::mount::mount_local_model_dir(&app, tiny_dst.clone()).await?;
    assert!(flm_ffi::state::get_local_backend().is_some());

    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    assert!(flm_ffi::state::get_local_backend().is_none());
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );

    flm_ffi::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);
    reset_app();
    drop(lock_guard);
    Ok(())
}

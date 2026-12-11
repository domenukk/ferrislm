// verification-level: V5
#![forbid(unsafe_code)]
//! Wave 3E Part-2E Gate R verification tests for SSOT remote URL validation,
//! cleartext HTTP probe credential blocking, remote model selector resolution,
//! same-slug explicit local checkpoint overrides, and `MOUNT_MUTEX` serialization.
#![cfg(test)]

use std::{
    error::Error,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use flm_chat::{ChatError, UserInput};
use flm_ffi::{
    AppConfig, FfiBackendConfig,
    api::{
        app::{configure_backend, init_app},
        catalogue::probe_remote_model_endpoint,
        config::{config_apply, patch_default_backend, patch_raw_toml},
        model::{GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT, select_model},
    },
    get_app, reset_app,
};

static PART2E_TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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
async fn test_gate_r_p2a_mount_remote_backend_ssot_url_validation_and_probe_cleartext_rejection()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();

    let temp = tempfile::tempdir()?;
    init_app(AppConfig {
        store_dir: temp.path().to_string_lossy().into_owned(),
        models_dir: Some("empty_models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    config_apply(patch_raw_toml(
        "schema_version = 1\n\n[[backends.remote]]\nid = \"remote\"\nprovider = \"openai\"\nendpoint = \"https://api.openai.com/v1/chat/completions\"\ndefault_model = \"gpt-5\"\n"
            .to_owned(),
    ))
    .await?;

    for malformed_url in [
        "https://api.openai.com../v1/chat/completions",
        "https://.api.openai.com/v1/chat/completions",
        "https://api..openai.com/v1/chat/completions",
        "https://127.0.0.1%2e1/v1/chat/completions",
        "https://127\u{3002}0\u{3002}0\u{3002}1/v1/chat/completions",
        "https://api.openai.com/v1/chat\\completions",
        "https://api.openai.com/v1/chat\x07completions",
    ] {
        let err = configure_backend(FfiBackendConfig::Remote {
            url: malformed_url.to_owned(),
            auth_token: None,
        })
        .await
        .expect_err(
            "malformed URL must be rejected by SSOT parse_endpoint_url in mount_remote_backend",
        );
        assert!(
            matches!(err, ChatError::InvalidArgument { .. }),
            "expected InvalidArgument for `{malformed_url}`, got: {err:?}"
        );
    }

    // Non-loopback cleartext HTTP model probe with api_key MUST fail loudly
    let probe_err = probe_remote_model_endpoint(
        "openai".to_owned(),
        "http://1.1.1.1:8080/v1".to_owned(),
        "gpt-5".to_owned(),
        Some("sk-secret-cleartext".to_owned()),
        None,
    )
    .await
    .expect_err(
        "public http:// model probe with api_key must fail loudly instead of leaking credentials",
    );
    assert!(
        probe_err.to_ascii_lowercase().contains("http"),
        "expected cleartext HTTP error message, got: {probe_err}"
    );

    // Loopback http:// probes for non-flm-serve presets (e.g. openai/custom) MUST fail loudly via SSRF check.
    let ssrf_err = probe_remote_model_endpoint(
        "openai".to_owned(),
        "http://127.0.0.1:18089/v1".to_owned(),
        "gpt-5".to_owned(),
        None,
        None,
    )
    .await
    .expect_err("non-flm-serve loopback probe must fail loudly instead of reporting Probed");
    assert!(
        ssrf_err.to_ascii_lowercase().contains("ssrf"),
        "expected SSRF error message, got: {ssrf_err}"
    );

    // Loopback http:// probes with api_key (127.0.0.1, localhost, and [::1] when bindable) succeed
    // against a live flm-serve stub and set verified_from_live_api = true.
    let v4_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let v4_port = v4_listener.local_addr()?.port();
    let v4_stub = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let body = r#"{"object":"list","data":[{"id":"flm-tiny","max_context_length":8192}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        for _ in 0..2 {
            match v4_listener.accept().await {
                Ok((mut stream, _)) => {
                    let mut req_buf = [0_u8; 1024];
                    if let Err(err) = stream.read(&mut req_buf).await {
                        tracing::debug!(error = %err, "stub read failed");
                    }
                    if let Err(err) = stream.write_all(response.as_bytes()).await {
                        tracing::debug!(error = %err, "stub write failed");
                    }
                }
                Err(err) => tracing::debug!(error = %err, "v4 stub accept failed"),
            }
        }
    });
    for loopback_url in [
        format!("http://127.0.0.1:{v4_port}"),
        format!("http://localhost:{v4_port}"),
    ] {
        let loopback_probed = probe_remote_model_endpoint(
            "flm-serve".to_owned(),
            loopback_url,
            "flm-tiny".to_owned(),
            Some("local-dev-token".to_owned()),
            None,
        )
        .await?;
        assert_eq!(loopback_probed.remote_model_id, "flm-tiny");
        assert!(loopback_probed.verified_from_live_api);
    }
    v4_stub.abort();

    match tokio::net::TcpListener::bind("[::1]:0").await {
        Ok(v6_listener) => {
            let v6_port = v6_listener.local_addr()?.port();
            let v6_stub = tokio::spawn(async move {
                use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
                let body =
                    r#"{"object":"list","data":[{"id":"flm-tiny","max_context_length":8192}]}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                match v6_listener.accept().await {
                    Ok((mut stream, _)) => {
                        let mut req_buf = [0_u8; 1024];
                        if let Err(err) = stream.read(&mut req_buf).await {
                            tracing::debug!(error = %err, "v6 stub read failed");
                        }
                        if let Err(err) = stream.write_all(response.as_bytes()).await {
                            tracing::debug!(error = %err, "v6 stub write failed");
                        }
                    }
                    Err(err) => tracing::debug!(error = %err, "v6 stub accept failed"),
                }
            });
            let v6_probed = probe_remote_model_endpoint(
                "flm-serve".to_owned(),
                format!("http://[::1]:{v6_port}"),
                "flm-tiny".to_owned(),
                Some("local-dev-token".to_owned()),
                None,
            )
            .await?;
            assert_eq!(v6_probed.remote_model_id, "flm-tiny");
            assert!(v6_probed.verified_from_live_api);
            v6_stub.abort();
        }
        Err(err) => tracing::debug!(error = %err, "IPv6 loopback unavailable in test host"),
    }

    // Unreachable loopback flm-serve MUST fail loudly (not silently report "Probed"), without SSRF rejection.
    let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let closed_port = closed_listener.local_addr()?.port();
    drop(closed_listener);
    let unreachable_err = probe_remote_model_endpoint(
        "flm-serve".to_owned(),
        format!("http://127.0.0.1:{closed_port}"),
        "flm-tiny".to_owned(),
        Some("local-dev-token".to_owned()),
        None,
    )
    .await
    .expect_err("unreachable flm-serve probe must fail loudly instead of returning inferred caps");
    assert!(
        unreachable_err
            .to_ascii_lowercase()
            .contains("probe failed"),
        "expected 'probe failed' message for unreachable flm-serve, got: {unreachable_err}"
    );
    assert!(
        !unreachable_err.to_ascii_lowercase().contains("ssrf"),
        "loopback flm-serve must not be rejected by SSRF policy, got: {unreachable_err}"
    );

    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_p1b_remote_selector_coverage_and_same_slug_explicit_local_override()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_p1b");
    let _tiny_dst = stage_tiny_model_in_store(&store_dir)?;

    std::fs::write(
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        r#"schema_version = 1

[routing]
default = "remote"

[[backends.remote]]
id = "corp-gw"
provider = "openai"
endpoint = "http://127.0.0.1:18089/v1/chat/completions"
default_model = "flm-tiny"
models = ["MixedCase-Remote-Slug"]

[[model_tiers.remote_models]]
preset = "openai"
remote_model_id = "gpt-5-omitted-id"

[[model_tiers.remote_models]]
preset = "flm_serve"
endpoint_url = "http://127.0.0.1:18089"
remote_model_id = "flm-tiny"

[[placement.peers]]
name = "dgx-spark"
url = "http://127.0.0.1:18090"
"#,
    )?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    // Switch routing.default to "local" while keeping local backend unmounted so any misclassified
    // remote selector in `select_model` would fall through to `ensure_ready_model_mounted` and mount `flm-tiny`!
    let app = get_app()?;
    flm_ffi::mount::teardown_mounted_local_backend(&app).await;
    config_apply(patch_default_backend("local".to_owned())).await?;
    assert!(flm_ffi::state::get_local_backend().is_none());

    for remote_selector in [
        "remote",
        "REMOTE",
        "corp-gw",
        "CORP-GW",
        "mixedcase-remote-slug",
        "openai/gpt-5-omitted-id",
        "OPENAI/GPT-5-OMITTED-ID",
        "gpt-5-omitted-id",
        "GPT-5-OMITTED-ID",
        "tier:small_cloud",
        "tier:cloud_small",
        "tier:large_cloud",
        "tier:cloud_large",
        "cloud:openai/gpt-5-omitted-id",
        "dgx-spark",
        "DGX-SPARK/qwen3",
        "flm_serve/flm-tiny",
    ] {
        assert!(
            flm_ffi::mount::is_known_remote_model_selector(&app, remote_selector),
            "`{remote_selector}` must be classified by is_known_remote_model_selector"
        );
        select_model(remote_selector.to_owned()).await?;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            flm_ffi::state::get_local_backend().is_none(),
            "known remote selector `{remote_selector}` must NEVER trigger local weight mount"
        );
    }

    // Now activate Remote execution serving `"flm-tiny"` (same slug as installed local `models/flm-tiny`!)
    config_apply(patch_default_backend("corp-gw".to_owned())).await?;
    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );
    assert!(flm_ffi::state::get_local_backend().is_none());

    // 1. Explicit `model_override("flm-tiny")` MUST mount the installed Ready local checkpoint
    flm_ffi::mount::ensure_target_model_mounted(
        &app,
        None,
        Some(&UserInput::text("hello local").with_model_override("flm-tiny")),
    )
    .await;
    assert!(
        matches!(
            app.capabilities().execution_path,
            flm_agent::ExecutionPath::GpuVulkan
                | flm_agent::ExecutionPath::WebGpu
                | flm_agent::ExecutionPath::CpuReference
        ),
        "explicit model_override(\"flm-tiny\") must mount Ready local checkpoint even when remote serves same slug"
    );
    assert!(flm_ffi::state::get_local_backend().is_some());

    // 2. Re-mount Remote, then explicit `/model flm-tiny` slash command MUST mount Ready local checkpoint
    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );
    flm_ffi::mount::ensure_target_model_mounted(
        &app,
        None,
        Some(&UserInput::text("/model flm-tiny")),
    )
    .await;
    assert!(
        matches!(
            app.capabilities().execution_path,
            flm_agent::ExecutionPath::GpuVulkan
                | flm_agent::ExecutionPath::WebGpu
                | flm_agent::ExecutionPath::CpuReference
        ),
        "explicit `/model flm-tiny` must mount Ready local checkpoint even when remote serves same slug"
    );
    assert!(flm_ffi::state::get_local_backend().is_some());

    // 3. Re-mount Remote, then explicit `select_model("flm-tiny")` MUST eagerly mount Ready local checkpoint
    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote
    );
    select_model("flm-tiny".to_owned()).await?;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !matches!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::GpuVulkan
            | flm_agent::ExecutionPath::WebGpu
            | flm_agent::ExecutionPath::CpuReference
    ) && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        matches!(
            app.capabilities().execution_path,
            flm_agent::ExecutionPath::GpuVulkan
                | flm_agent::ExecutionPath::WebGpu
                | flm_agent::ExecutionPath::CpuReference
        ),
        "select_model(\"flm-tiny\") must eagerly mount Ready local checkpoint even when remote serves same slug"
    );
    assert!(flm_ffi::state::get_local_backend().is_some());

    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_p1b_explicit_tier_mount_serialized_under_mount_mutex()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(true, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_mutex");
    let tiny_dst = stage_tiny_model_in_store(&store_dir)?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;
    let app = get_app()?;
    flm_ffi::mount::teardown_mounted_local_backend(&app).await;

    config_apply(patch_raw_toml(
        r#"schema_version = 1

[routing]
default = "local"

[[placement.peers]]
name = "dgx-spark"
url = "http://127.0.0.1:18095"
"#
        .to_owned(),
    ))
    .await?;

    drop(flm_ffi::mount::drain_operation_progress_events());
    let mut prog_rx = flm_ffi::mount::subscribe_operation_progress_events();

    // Start an Explicit local mount that holds MOUNT_MUTEX across spawn_blocking
    let local_mount_task = tokio::spawn({
        let app_local = Arc::clone(&app);
        let dir_local = tiny_dst.clone();
        async move {
            flm_ffi::mount::mount_local_model_dir_with_origin(
                &app_local,
                dir_local,
                flm_ffi::mount::LocalMountOrigin::Explicit,
            )
            .await
        }
    });

    while let Ok(ev) = prog_rx.recv().await {
        if ev.stage == flm_chat::OperationStage::InitializingDevice {
            break;
        }
    }

    // While local_mount_task holds MOUNT_MUTEX in spawn_blocking, set default preset to peer model
    // and invoke `ensure_target_model_mounted_with_origin(..., Explicit)`.
    // Because MOUNT_MUTEX serializes `mount_tier_target_backend` for Explicit too, this MUST wait
    // until `local_mount_task` finishes and only THEN switch backend_router to Remote!
    app.set_default_preset_model("dgx-spark/peer-model").await;
    let explicit_tier_task = tokio::spawn({
        let app_tier = Arc::clone(&app);
        async move {
            flm_ffi::mount::ensure_target_model_mounted_with_origin(
                &app_tier,
                None,
                None,
                flm_ffi::mount::LocalMountOrigin::Explicit,
            )
            .await;
        }
    });

    local_mount_task.await??;
    explicit_tier_task.await?;

    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote,
        "Explicit mount_tier_target_backend must serialize behind MOUNT_MUTEX so in-flight local mount cannot clobber it"
    );

    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);
    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_part2f_p1_1_and_p2_1_numeric_ipv4_ssrf_and_remote_routing_classification()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_part2f_ssrf");
    drop(stage_tiny_model_in_store(&store_dir)?);

    // Seed agent.toml with routing.default = "openai/gpt-5-omitted-id" (P2-1: must NOT auto-mount flm-tiny!)
    std::fs::write(
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        r#"schema_version = 1

[routing]
default = "openai/gpt-5-omitted-id"

[[backends.remote]]
id = "remote"
provider = "openai"
endpoint = "https://api.openai.com/v1/chat/completions"
default_model = "gpt-5"

[[model_tiers.remote_models]]
preset = "openai"
remote_model_id = "gpt-5-omitted-id"

[[placement.peers]]
name = "dgx-spark"
url = "http://127.0.0.1:18090"
"#,
    )?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    tokio::time::sleep(Duration::from_millis(200)).await;
    let app = get_app()?;
    assert!(
        flm_ffi::mount::is_remote_execution_or_routing_active(&app),
        "routing.default = `openai/gpt-5-omitted-id` must be classified as remote"
    );
    assert!(
        flm_ffi::state::get_local_backend().is_none(),
        "init_app must NOT auto-mount flm-tiny when routing.default targets a remote_models entry"
    );

    for active_remote_routing in [
        "tier: small_cloud",
        "tier: large_cloud",
        "tier:  cloud_large ",
        "openai/gpt-5-omitted-id",
        "gpt-5-omitted-id",
        "dgx-spark",
        "dgx-spark/qwen3",
        "DGX-SPARK/qwen3",
    ] {
        config_apply(patch_default_backend(active_remote_routing.to_owned())).await?;
        assert!(
            flm_ffi::mount::is_remote_execution_or_routing_active(&app),
            "routing.default = `{active_remote_routing}` MUST be classified as remote"
        );
    }
    for local_tier_routing in ["tier: tiny", "tier: small", "tier: large"] {
        config_apply(patch_default_backend(local_tier_routing.to_owned())).await?;
        assert!(
            !flm_ffi::mount::is_remote_execution_or_routing_active(&app),
            "routing.default = `{local_tier_routing}` must NOT be classified as remote"
        );
    }

    // [P1-1]: Reject all octal/hex/decimal/shorthand IPv4 SSRF URLs at FFI mount & probe boundaries
    for numeric_ssrf_url in [
        "http://0177.0.0.1:18089/v1/chat/completions",
        "http://0x7f000001:18089/v1/chat/completions",
        "http://2130706433:18089/v1/chat/completions",
        "http://127.1:18089/v1/chat/completions",
        "https://0xa9fea9fe/v1/chat/completions",
        "https://2852039166/v1/chat/completions",
        "https://10.1/v1/chat/completions",
        "http://0:18089/v1/chat/completions",
    ] {
        let mount_err = configure_backend(FfiBackendConfig::Remote {
            url: numeric_ssrf_url.to_owned(),
            auth_token: None,
        })
        .await
        .expect_err("alternative numeric IPv4 must be rejected in configure_backend(Remote)");
        assert!(
            matches!(mount_err, ChatError::InvalidArgument { .. }),
            "expected InvalidArgument for `{numeric_ssrf_url}`, got: {mount_err:?}"
        );

        let probe_err = probe_remote_model_endpoint(
            "openai".to_owned(),
            numeric_ssrf_url.to_owned(),
            "gpt-5".to_owned(),
            None,
            None,
        )
        .await
        .expect_err("alternative numeric IPv4 must be rejected in probe_remote_model_endpoint");
        assert!(
            probe_err.contains("invalid endpoint authority host"),
            "expected invalid authority host error for `{numeric_ssrf_url}`, got: {probe_err}"
        );
    }

    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_part2f_p1_2_gguf_and_model_spec_checkpoints_ready_teardown_and_no_enotdir()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(true, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_part2f_gguf");
    let tiny_dst = stage_tiny_model_in_store(&store_dir)?;
    let models_dir = store_dir.join("models");

    // Stage 1: `model_spec.json` checkpoint directory (no `config.json`)
    let spec_dir = models_dir.join("spec-checkpoint");
    std::fs::create_dir_all(&spec_dir)?;
    let tiny_engine =
        flm_engine::Engine::load(flm_ffi::mount::shared_compute_device()?, &tiny_dst)?;
    std::fs::write(
        spec_dir.join(flm_chat::FILE_MODEL_SPEC),
        serde_json::to_vec(tiny_engine.model.spec())?,
    )?;
    std::fs::write(spec_dir.join("weights.flm"), b"spec-weights")?;
    drop(tiny_engine);

    // Stage 2: GGUF directory (no `config.json`, non-mmproj `.gguf` weight file)
    let gguf_dir = models_dir.join("gguf-dir-checkpoint");
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::write(gguf_dir.join("model-q4_0.gguf"), b"GGUF\x03\x00\x00\x00")?;

    // Stage 3: Top-level single-file `.gguf` checkpoint + ignored `mmproj` file + empty dir
    let single_gguf_path = models_dir.join("single-gguf-checkpoint.gguf");
    std::fs::write(
        &single_gguf_path,
        b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    )?;
    let mmproj_path = models_dir.join("mmproj-projector-f16.gguf");
    std::fs::write(&mmproj_path, b"GGUF\x03\x00\x00\x00")?;
    let empty_dir = models_dir.join("empty-stub");
    std::fs::create_dir_all(&empty_dir)?;

    // Configure remote backend with same slugs so ONLY genuinely ready on-disk local checkpoints
    // win same-slug local resolution!
    std::fs::write(
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        r#"schema_version = 1

[routing]
default = "remote"

[[backends.remote]]
id = "remote"
provider = "openai"
endpoint = "http://127.0.0.1:18089/v1/chat/completions"
default_model = "spec-checkpoint"
models = [
  "spec-checkpoint",
  "gguf-dir-checkpoint",
  "single-gguf-checkpoint",
  "synthetic-stub",
  "empty-stub",
  "mmproj-projector-f16"
]
"#,
    )?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;
    let app = get_app()?;

    // Register synthetic Ready statuses for nonexistent/empty/mmproj stubs
    app.set_model_status("synthetic-stub", flm_chat::ModelStatus::Ready, None)
        .await;
    app.set_model_status("empty-stub", flm_chat::ModelStatus::Ready, None)
        .await;
    app.catalogue()
        .write()
        .await
        .register_model(flm_chat::ModelEntry::new(
            "mmproj-projector-f16",
            mmproj_path.clone(),
            flm_chat::ModelStatus::Ready,
            24,
            None,
        ));

    // Ready on-disk `model_spec.json`, GGUF dir, and single-file `.gguf` MUST resolve as local checkpoints
    for valid_local in [
        "spec-checkpoint",
        "gguf-dir-checkpoint",
        "single-gguf-checkpoint",
        "single-gguf-checkpoint.gguf",
    ] {
        assert!(
            flm_ffi::mount::is_ready_local_checkpoint_id(&app, valid_local).await,
            "`{valid_local}` must be accepted as a ready on-disk local checkpoint"
        );
    }
    // Synthetic nonexistent, empty dir, and mmproj stubs MUST be rejected
    for rejected_stub in ["synthetic-stub", "empty-stub", "mmproj-projector-f16"] {
        assert!(
            !flm_ffi::mount::is_ready_local_checkpoint_id(&app, rejected_stub).await,
            "stub `{rejected_stub}` must NOT be accepted as a ready on-disk local checkpoint"
        );
    }

    // Verify `Engine::load` on single `.gguf` file never fails with Linux `ENOTDIR` ("Not a directory")
    let eng_err =
        match flm_engine::Engine::load(flm_ffi::mount::shared_compute_device()?, &single_gguf_path)
        {
            Ok(eng) => {
                drop(eng);
                String::new()
            }
            Err(err) => err.to_string(),
        };
    assert!(
        !eng_err.to_ascii_lowercase().contains("not a directory")
            && !eng_err.contains("os error 20"),
        "Engine::load on single .gguf file must guard generation_config.json with dir.is_dir() to avoid ENOTDIR, got: {eng_err}"
    );

    // Mount `flm-tiny` first, then mount `single_gguf_path`: `model_dir.is_dir() || model_dir.is_file()`
    // MUST run `teardown_mounted_local_backend` so `flm-tiny` does not stay mounted!
    flm_ffi::mount::mount_local_model_dir(&app, tiny_dst).await?;
    assert!(flm_ffi::state::get_local_backend().is_some());
    let single_mount_res = flm_ffi::mount::mount_local_model_dir(&app, single_gguf_path).await;
    assert!(
        single_mount_res.is_err(),
        "minimal header-only GGUF fails weight validation after teardown"
    );
    assert!(
        flm_ffi::state::get_local_backend().is_none(),
        "mounting a single-file .gguf checkpoint MUST tear down the previously mounted local backend"
    );

    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);
    reset_app();
    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_gate_r_part2f_p1_3_monotonic_selection_generation_prevents_stale_local_clobber()
-> Result<(), Box<dyn Error>> {
    let lock_guard = PART2E_TEST_MUTEX.lock().await;
    reset_app();
    assert_eq!(
        flm_ffi::mount::current_model_selection_generation(),
        0,
        "reset_app must reset selection generation counter cleanly"
    );
    GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT.store(false, Ordering::SeqCst);

    let temp_root = tempfile::tempdir()?;
    let store_dir = temp_root.path().join("store_part2f_gen");
    let tiny_dst = stage_tiny_model_in_store(&store_dir)?;

    std::fs::write(
        store_dir.join(flm_config::CONFIG_FILE_NAME),
        r#"schema_version = 1

[routing]
default = "remote"

[[backends.remote]]
id = "remote"
provider = "openai"
endpoint = "http://127.0.0.1:18089/v1/chat/completions"
default_model = "remote-gpt"

[[placement.peers]]
name = "dgx-spark"
url = "http://127.0.0.1:18095"
"#,
    )?;

    init_app(AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some("models".to_owned()),
        max_conversations: Some(8),
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(64),
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;
    let app = get_app()?;
    flm_ffi::mount::teardown_mounted_local_backend(&app).await;

    // Race 1: Explicit `select_model("flm-tiny")` enters `spawn_blocking` (`InitializingDevice`),
    // then user immediately calls `select_model("dgx-spark/qwen3")`!
    flm_ffi::mount::clear_live_inference_phases();
    drop(flm_ffi::mount::drain_operation_progress_events());
    let mut prog_rx = flm_ffi::mount::subscribe_operation_progress_events();

    select_model("flm-tiny".to_owned()).await?;
    let gen_after_local = flm_ffi::mount::current_model_selection_generation();
    assert!(gen_after_local >= 1);

    while let Ok(ev) = prog_rx.recv().await {
        if ev.stage == flm_chat::OperationStage::InitializingDevice {
            break;
        }
    }

    // `select_model("dgx-spark/qwen3")` increments generation, waits on `MOUNT_MUTEX` while the
    // superseded local load finishes & aborts cleanly, and mounts the peer remote backend!
    select_model("dgx-spark/qwen3".to_owned()).await?;
    let gen_after_peer = flm_ffi::mount::current_model_selection_generation();
    assert!(gen_after_peer > gen_after_local);

    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote,
        "select_model(\"dgx-spark/qwen3\") must win and mount Remote under MOUNT_MUTEX"
    );
    assert!(
        flm_ffi::state::get_local_backend().is_none(),
        "superseded local mount must abort and reclaim weights instead of committing LocalBackend"
    );
    let active_preset_model = app
        .presets()
        .read()
        .await
        .get(&flm_chat::PresetId::assistant())
        .and_then(|p| p.model.clone());
    assert_eq!(
        active_preset_model.as_deref(),
        Some("dgx-spark/qwen3"),
        "superseded local mount must NOT clobber newer default_preset_model"
    );
    assert!(
        flm_ffi::mount::recent_live_inference_phases().is_empty(),
        "aborted superseded mount must purge transient live phases"
    );

    // Race 2: Explicit `mount_local_model_dir` in `spawn_blocking` superseded by `configure_backend(Remote)`
    drop(flm_ffi::mount::drain_operation_progress_events());
    let mut prog_rx2 = flm_ffi::mount::subscribe_operation_progress_events();
    let stale_local_task = tokio::spawn({
        let app_clone = Arc::clone(&app);
        async move { flm_ffi::mount::mount_local_model_dir(&app_clone, tiny_dst).await }
    });
    while let Ok(ev) = prog_rx2.recv().await {
        if ev.stage == flm_chat::OperationStage::InitializingDevice {
            break;
        }
    }
    configure_backend(FfiBackendConfig::Remote {
        url: "http://127.0.0.1:18089/v1/chat/completions".to_owned(),
        auth_token: None,
    })
    .await?;
    stale_local_task.await??;

    assert_eq!(
        app.capabilities().execution_path,
        flm_agent::ExecutionPath::Remote,
        "configure_backend(Remote) must increment selection generation and supersede in-flight local mount"
    );
    assert!(flm_ffi::state::get_local_backend().is_none());

    reset_app();
    assert_eq!(flm_ffi::mount::current_model_selection_generation(), 0);
    drop(lock_guard);
    Ok(())
}

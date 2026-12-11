use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    time::Duration,
};

use super::*;

fn load_tiny_test_engine(dir: &Path) -> (Engine, BackendKind, String) {
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 1,
        ..Default::default()
    };
    spec.create_in_dir(dir).expect("create tiny spec");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(dir, spec.vocab_size)
        .expect("write tokenizer");
    let load =
        |k| crate::backend::load_engine_with_slots(dir, None, k, true, Some(flm_stream::MIN_SLOTS));
    let (engine, backend_kind) = match load(BackendKind::Vulkan) {
        Ok(eng) => (eng, BackendKind::Vulkan),
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan unavailable; using CPU");
            (load(BackendKind::Cpu).expect("CPU"), BackendKind::Cpu)
        }
    };
    let expected_device_name = if backend_kind == BackendKind::Vulkan {
        crate::backend::vulkan_context(engine.model.context.as_ref())
            .expect("Vulkan context")
            .device_info()
            .name
            .clone()
    } else {
        engine.model.context.name().to_owned()
    };
    (engine, backend_kind, expected_device_name)
}

#[test]
fn test_engine_backend_capabilities_returns_genuine_adapter_name() {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_serve_caps")
        .tempdir()
        .expect("create temp dir");
    let (engine, backend_kind, expected_device_name) = load_tiny_test_engine(temp_dir.path());
    let backend = Arc::new(
        build_serve_runtime_backend_default(
            Arc::new(engine),
            "edge0-tiny-test".to_owned(),
            backend_kind,
            temp_dir.path(),
            None,
        )
        .expect("construct RuntimeBackend"),
    );

    let server = flm_serve::Server::bind("127.0.0.1:0", backend, ServeConfig::default())
        .expect("bind server");
    let port = server.local_addr().expect("local addr").port();
    let server_arc = Arc::new(server);
    let s_clone = Arc::clone(&server_arc);
    let handle = std::thread::spawn(move || {
        if let Err(e) = s_clone.run_sync() {
            tracing::debug!("Server exited: {e}");
        }
    });

    let mut stream = (0..50)
        .find_map(|attempt| match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::trace!(attempt, error = %err, "Waiting for server");
                std::thread::sleep(Duration::from_millis(10));
                None
            }
        })
        .expect("connect to server");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("set read timeout");
    let req = format!(
        "GET /v1/flm/capabilities HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).expect("write request");
    stream.flush().expect("flush request");

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read status line");
    assert!(line.contains("200 OK"), "unexpected status line: {line}");
    loop {
        line.clear();
        let n = reader.read_line(&mut line).expect("read header line");
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }
    let mut body = String::new();
    reader.read_to_string(&mut body).expect("read body");
    server_arc.shutdown();
    if let Err(e) = handle.join() {
        tracing::warn!("Server thread join failed: {e:?}");
    }

    let caps: flm_serve::CapabilitiesResponse =
        serde_json::from_str(&body).expect("deserialize capabilities");
    assert_eq!(caps.model, "edge0-tiny-test");
    assert_eq!(caps.device.device_name, expected_device_name);
    assert_ne!(caps.device.device_name, "Mock Compute Device");
}

#[tokio::test]
async fn test_open_serve_trajectory_store_async_returns_fallback_pid_dir_when_primary_unavailable()
{
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let primary_dir = temp_dir.path().join(SERVE_STATE_SUBDIR);
    std::fs::write(&primary_dir, b"occupied-by-non-directory")
        .expect("occupy primary serve_state path so open_shared_chat_app fails");

    let cfg = flm_config::FlmConfig::default();
    let (attachment, opened_dir) =
        open_serve_trajectory_store_async(temp_dir.path(), temp_dir.path(), &cfg, None, None, None)
            .await;
    assert!(
        matches!(
            attachment,
            flm_serve::state::TrajectoryStoreAttachment::Attached(_)
        ),
        "fallback serve_state.<pid> must attach cleanly when primary serve_state is locked"
    );
    let expected_fallback = temp_dir
        .path()
        .join(format!("{SERVE_STATE_SUBDIR}.{}", std::process::id()));
    assert_eq!(
        opened_dir, expected_fallback,
        "open_serve_trajectory_store_async must return the actual opened fallback directory"
    );
}

#[test]
fn test_serve_unified_startup_wires_effective_config_live_backend_mounter_webhooks_and_pairing() {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_serve_unified")
        .tempdir()
        .expect("create temp dir");
    let model_dir = temp_dir.path().join("tiny_model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let shared_store_dir = temp_dir.path().join("shared_store");
    let workdir = temp_dir.path().join("workspace");
    std::fs::create_dir_all(&shared_store_dir).expect("create shared store dir");
    std::fs::create_dir_all(&workdir).expect("create workdir");

    // Write user-layer agent.toml with custom scheduling quantum and orchestrator mode.
    std::fs::write(
        shared_store_dir.join(crate::cmd::DEFAULT_AGENT_TOML_FILENAME),
        "[scheduling]\nquantum_tokens = 128\n\n[model_tiers]\norchestrator_subagent_mode = \"prefer_small_subagents\"\n",
    )
    .expect("write user agent.toml");

    let (engine, backend_kind, _dev_name) = load_tiny_test_engine(&model_dir);
    let serve_backend: Arc<dyn InferenceBackend> = Arc::new(
        build_serve_runtime_backend_default(
            Arc::new(engine),
            "synthetic-served-model".to_owned(),
            backend_kind,
            &model_dir,
            None,
        )
        .expect("construct RuntimeBackend"),
    );
    let agent_backend: Arc<dyn flm_agent::InferenceBackend> = Arc::new(
        flm_serve::api::flm_slash::ServeAgentBackendAdapter::new(Arc::clone(&serve_backend)),
    );

    let mut flm_cfg = flm_config::FlmConfig::default();
    flm_cfg.scheduling.quantum_tokens = 128;
    flm_cfg.sampling.max_output_tokens = 777;
    flm_cfg.webhooks.insert(
        "ci-hook".to_owned(),
        flm_config::WebhookEndpointConfig {
            enabled: true,
            secret_key_name: "FLM_TEST_WEBHOOK_SECRET".to_owned(),
            ..flm_config::WebhookEndpointConfig::default()
        },
    );

    let mut serve_cfg = ServeConfig::default();
    "127.0.0.1".clone_into(&mut serve_cfg.host);
    serve_cfg.port = 18_421;
    serve_cfg.api_key = Some("serve-pair-secret-token".to_owned());

    let serve_args = ServeArgs {
        model_dir: &model_dir,
        arch: None,
        host: "127.0.0.1",
        port: 18_421,
        verbose: false,
        backend: backend_kind,
        no_prerouter: true,
        slots: Some(flm_stream::MIN_SLOTS),
        moe_prefetch: None,
        threads: Some(1),
        threads_batch: Some(1),
        layers: None,
        activation_dtype: None,
        topology: None,
        ring_transport: None,
        prefill_microbatch: None,
        mtp_draft_tokens: None,
        gpu_prewake: false,
        pair_listen: true,
        node_name: Some("serve-node-alpha"),
        prefill_ondemand: false,
    };

    let prev_orch = crate::cmd::agent::cli_orchestrator_mode_override();
    crate::cmd::agent::set_cli_orchestrator_mode_override(Some(
        flm_config::OrchestratorSubagentMode::Disabled,
    ));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build test tokio runtime");
    let startup_res = gateway::start_serve_unified_startup(gateway::ServeUnifiedStartupContext {
        args: &serve_args,
        flm_cfg: &flm_cfg,
        workdir: &workdir,
        config: &serve_cfg,
        layer_range_role: &crate::cmd::serve_layer_range::LayerRangeRole::Single,
        shared_store_dir: &shared_store_dir,
        serve_backend: &serve_backend,
        agent_backend,
        rt_handle: rt.handle().clone(),
    });
    crate::cmd::agent::set_cli_orchestrator_mode_override(prev_orch);
    let startup = startup_res.expect("unified serve startup must succeed");

    // 1. Pairing URI must be emitted for `--pair-listen` with configured node slug and auth token.
    let pair_uri = startup
        .pairing_uri
        .as_ref()
        .expect("pairing URI must be populated when --pair-listen is enabled")
        .to_uri_string();
    assert!(
        pair_uri.starts_with("flm-node://pair?"),
        "unexpected pairing URI: {pair_uri}"
    );
    assert!(
        pair_uri.contains("serve-node-alpha"),
        "pairing URI must contain node name: {pair_uri}"
    );

    // 2. Webhook hub must register configured webhooks from FlmConfig.
    assert!(
        startup.webhook_hub.endpoint("ci-hook").is_some(),
        "unified startup must register configured webhooks"
    );

    // 3. TrajectoryStore ChatApp must have the real served backend (not HeadlessNoopBackend),
    //    a live LocalModelMounter, user agent.toml config, and CLI --orchestrator-mode override.
    let flm_serve::state::TrajectoryStoreAttachment::Attached(ref app) = startup.trajectory_store
    else {
        panic!("expected Attached ChatApp from unified serve startup");
    };
    assert_eq!(app.backend().model_id(), "synthetic-served-model");
    assert_ne!(
        app.backend().caps().execution_path,
        flm_agent::ExecutionPath::Mock,
        "flm serve ChatApp must attach the real served backend, never HeadlessNoopBackend"
    );
    assert!(
        app.local_model_mounter().is_some(),
        "flm serve ChatApp must attach a live LocalModelMounter"
    );
    assert!(
        rt.block_on(app.model_status("synthetic-served-model"))
            .is_ready(),
        "served model must be registered Ready in ChatApp catalogue"
    );
    let snap = app.config_snapshot();
    assert_eq!(
        snap.scheduling.quantum_tokens, 128,
        "flm serve ChatApp must read user-layer agent.toml instead of empty serve_state/agent.toml"
    );
    assert_eq!(
        app.inner()
            .effective_tier_config()
            .model_tiers
            .orchestrator_subagent_mode,
        flm_config::OrchestratorSubagentMode::Disabled,
        "CLI --orchestrator-mode override must beat user agent.toml in flm serve ChatApp"
    );

    startup.shutdown_and_join();
}

#[test]
fn test_detect_serve_mtp_draft_tokens_from_iter() {
    assert_eq!(
        detect_serve_mtp_draft_tokens_from_iter(["flm", "serve", "m"]),
        None
    );
    assert_eq!(
        detect_serve_mtp_draft_tokens_from_iter(["flm", "serve", "m", "--mtp-draft-tokens", "3"]),
        Some(3)
    );
    assert_eq!(
        detect_serve_mtp_draft_tokens_from_iter(["flm", "serve", "m", "--mtp-draft-tokens=0"]),
        Some(0)
    );
}

#[test]
fn test_l208_p1_4_probe_mmproj_audio_and_reject_non_strata_loop_flags() {
    // 1. Real staged dual vision+audio mmproj (`d1-Omni-2B`) must report BOTH vision & audio.
    if let Some(d1_gguf) = std::env::var_os("FLM_LFM3_GGUF_PATH").map(std::path::PathBuf::from)
        && d1_gguf.is_file()
    {
        let caps = probe_local_model_capabilities(&d1_gguf);
        assert!(caps.vision, "d1-Omni-2B sibling mmproj must report vision");
        assert!(
            caps.audio,
            "d1-Omni-2B sibling mmproj must report audio (P1-4)"
        );
    }

    // 2. Passing `--loop-depth` or `--loop-adapter` on a non-Strata model must fail loudly.
    let tmp = tempfile::tempdir().expect("tempdir");
    let args = ServeArgs {
        model_dir: tmp.path(),
        arch: None,
        host: "127.0.0.1",
        port: 0,
        verbose: false,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: None,
        moe_prefetch: None,
        threads: Some(1),
        threads_batch: Some(1),
        layers: None,
        activation_dtype: None,
        topology: None,
        ring_transport: None,
        prefill_microbatch: None,
        mtp_draft_tokens: None,
        gpu_prewake: false,
        pair_listen: false,
        node_name: None,
        prefill_ondemand: false,
    };
    let flm_cfg = flm_config::FlmConfig::default();
    let serve_cfg = ServeConfig::default();
    let err = match load_single_serve_backend(
        tmp.path(),
        &args,
        &flm_cfg,
        &serve_cfg,
        &crate::cmd::serve_layer_range::LayerRangeRole::Single,
        None,
        Some(4),
    ) {
        Ok(_) => panic!("Non-Strata model must reject --loop-depth loudly"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("--loop-adapter and --loop-depth are only supported for Strata packs"),
        "Unexpected error for non-Strata --loop-depth: {err}"
    );
}

use super::*;

static FIT_OVERRIDE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct FitOverrideRestoreGuard(Option<CliFitOverrides>);

impl Drop for FitOverrideRestoreGuard {
    fn drop(&mut self) {
        set_cli_fit_overrides(self.0.take());
    }
}

#[test]
fn init_context_cpu_returns_cpu_device_without_vulkan() {
    let device = init_context(BackendKind::Cpu).expect("CPU context initialization must succeed");
    assert_eq!(device.name(), "cpu");
    assert!(vulkan_context(&*device).is_none());
    assert!(
        device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some()
    );
    assert_eq!(backend_kind_of(&*device), BackendKind::Cpu);
}

#[test]
fn backend_kind_default_matches_platform_target() {
    let default_backend = BackendKind::default();
    #[cfg(windows)]
    assert_eq!(default_backend, BackendKind::Wgpu);
    #[cfg(not(windows))]
    assert_eq!(default_backend, BackendKind::Vulkan);
}

#[test]
fn resolve_model_dir_resolves_32b_alias_and_marker() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let dir_35b = tmp.path().join("edge0-35b");
    std::fs::create_dir_all(&dir_35b).expect("create edge0-35b");
    std::fs::write(dir_35b.join(FILE_CONFIG_JSON), b"{}").expect("write config");

    let dir_32b = tmp.path().join("edge0-32b");
    assert_eq!(resolve_model_dir(&dir_32b), dir_35b);

    let marker_alias = tmp.path().join("custom-alias");
    std::fs::create_dir_all(&marker_alias).expect("create custom-alias");
    std::fs::write(marker_alias.join(FILE_ALIAS_MARKER), "edge0-35b\n").expect("write marker");
    assert_eq!(resolve_model_dir(&marker_alias), dir_35b);
}

#[test]
fn test_validate_not_unsupported_gguf_allows_valid_gguf_and_rejects_mmproj_only() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let gguf_file = tmp.path().join("model.gguf");
    std::fs::write(&gguf_file, b"GGUF\x03\x00\x00\x00").expect("write gguf");
    assert!(validate_not_unsupported_gguf(&gguf_file, &gguf_file).is_ok());

    let gguf_dir = tmp.path().join("gguf_model");
    std::fs::create_dir_all(&gguf_dir).expect("create gguf dir");
    std::fs::write(gguf_dir.join("model.gguf"), b"GGUF\x03\x00\x00\x00").expect("write gguf");
    std::fs::write(gguf_dir.join("config.json"), b"{}").expect("write config");
    assert!(validate_not_unsupported_gguf(&gguf_dir, &gguf_dir).is_ok());
    assert_eq!(
        gguf::resolve_gguf_entry(&gguf_dir),
        Some(gguf_dir.join("model.gguf"))
    );

    let mmproj_only_dir = tmp.path().join("mmproj_only");
    std::fs::create_dir_all(&mmproj_only_dir).expect("create mmproj dir");
    std::fs::write(
        mmproj_only_dir.join("mmproj-f16.gguf"),
        b"GGUF\x03\x00\x00\x00",
    )
    .expect("write mmproj");
    let err = validate_not_unsupported_gguf(&mmproj_only_dir, &mmproj_only_dir).unwrap_err();
    assert!(err.to_string().contains("mmproj"));

    std::fs::write(gguf_dir.join("model.safetensors"), b"").expect("write safetensors");
    assert!(validate_not_unsupported_gguf(&gguf_dir, &gguf_dir).is_ok());
}

#[test]
fn test_format_missing_model_config_error_includes_onboarding_guidance() {
    let auto_err = format_missing_model_config_error(Path::new("."), Path::new("."));
    assert_eq!(
        auto_err,
        "No local model found. Run 'flm download qwen3.5-4b' or pass '--provider <name>'."
    );
    assert!(!auto_err.contains("config.json not found in ."));

    let named_err =
        format_missing_model_config_error(Path::new("qwen3.5-9b"), Path::new("qwen3.5-9b"));
    assert!(named_err.contains("flm download qwen3.5-9b"));
    assert!(!named_err.contains("config.json not found in ."));
}

#[test]
fn test_resolve_model_dir_consults_agent_toml_model_path_and_default_model() {
    struct StoreOverrideReset(Option<std::path::PathBuf>);
    impl Drop for StoreOverrideReset {
        fn drop(&mut self) {
            flm_config::store::set_cli_store_dir_override(self.0.take());
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let store_dir = tmp.path().join("store");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");
    let mut trust = flm_config::workspace::WorkspaceTrustStore::default();
    assert!(trust.trust(tmp.path()));
    trust
        .save(&flm_config::workspace::WorkspaceTrustStore::path_in(
            &store_dir,
        ))
        .expect("save trusted_workspaces.toml");
    let prev_store = flm_config::store::cli_store_dir_override();
    flm_config::store::set_cli_store_dir_override(Some(store_dir));
    let _reset_guard = StoreOverrideReset(prev_store);

    let ckpt_dir = tmp.path().join("custom_ckpt");
    std::fs::create_dir_all(&ckpt_dir).expect("create ckpt_dir");
    std::fs::write(ckpt_dir.join("config.json"), b"{}").expect("write config.json");

    let ckpt_toml_escaped = ckpt_dir.display().to_string().replace('\\', "\\\\");
    std::fs::write(
        tmp.path().join("agent.toml"),
        format!(
            "schema_version = 1\n[backends.local]\nenabled = true\nmodel_path = \"{ckpt_toml_escaped}\"\n"
        ),
    )
    .expect("write agent.toml");
    assert_eq!(resolve_model_dir_in(Path::new("."), tmp.path()), ckpt_dir);

    let alias_dir = tmp.path().join("models").join("qwen3.5-4b");
    std::fs::create_dir_all(&alias_dir).expect("create alias_dir");
    std::fs::write(alias_dir.join("config.json"), b"{}").expect("write alias config.json");
    std::fs::write(
        tmp.path().join("agent.toml"),
        "schema_version = 1\n[backends.local]\nenabled = true\ndefault_model = \"qwen3.5-4b\"\n",
    )
    .expect("overwrite agent.toml");
    assert_eq!(resolve_model_dir_in(Path::new("."), tmp.path()), alias_dir);
}

#[test]
fn test_cli_fit_overrides_leave_free_ram_and_memory_mode() {
    let mut overrides = CliFitOverrides::default();
    let args = vec![
        "flm".to_owned(),
        "--leave-free-ram".to_owned(),
        "4 GiB".to_owned(),
        "--memory-mode".to_owned(),
        "coexist".to_owned(),
        "--max-ram=8GiB".to_owned(),
    ];
    apply_cli_fit_args_onto(&mut overrides, &args);
    assert_eq!(overrides.leave_free_ram.as_deref(), Some("4 GiB"));
    assert_eq!(
        overrides.memory_mode,
        Some(flm_config::MemoryCoexistenceMode::CoexistFriendly)
    );
    assert_eq!(overrides.memory_ceiling.as_deref(), Some("8GiB"));
    assert_eq!(
        parse_memory_ceiling_str(overrides.leave_free_ram.as_deref().expect("leave_free_ram")),
        Some(4 * flm_config::GIB_BYTES)
    );

    let mut eq_overrides = CliFitOverrides::default();
    let eq_args = vec![
        "flm".to_owned(),
        "--leave-free-ram=2GiB".to_owned(),
        "--memory-mode=max".to_owned(),
    ];
    apply_cli_fit_args_onto(&mut eq_overrides, &eq_args);
    assert_eq!(eq_overrides.leave_free_ram.as_deref(), Some("2GiB"));
    assert_eq!(
        eq_overrides.memory_mode,
        Some(flm_config::MemoryCoexistenceMode::MaxPerformance)
    );
}

#[test]
fn test_build_local_runtime_backend_clamps_caps_to_fitted_kv_pages() {
    use flm_agent::InferenceBackend as _;
    const FITTED_CTX_TOKENS: usize = 4_096;
    const TOKENS_PER_PAGE: usize = flm_common::policy::DEFAULT_TOKENS_PER_PAGE;

    let tiny = flm_testkit::TinyModelSpec {
        num_layers: 2,
        num_experts: 0,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let mut cfg = flm_model::ModelConfig::from_json_str(&tiny.config_json_string()).expect("cfg");
    cfg.max_position_embeddings = 262_144;
    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(flm_model::model::Model::zeros(device, &cfg));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let mut engine = Engine::with_stream_options(
        model,
        tokenizer,
        GenerationConfig::default(),
        flm_stream::StreamOptions::default(),
    )
    .expect("engine");
    engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
        max_pages: FITTED_CTX_TOKENS.div_ceil(TOKENS_PER_PAGE),
        tokens_per_page: TOKENS_PER_PAGE,
    };

    let (local_backend, _plan) = build_local_runtime_backend_from_engine(engine, None, None, false)
        .expect("build_local_runtime_backend_from_engine");
    assert_eq!(
        local_backend.caps().max_context_length.get(),
        u32::try_from(FITTED_CTX_TOKENS).expect("u32"),
        "CLI LocalBackend must clamp advertised max_context_length to fitted KV page budget"
    );
}

#[test]
fn test_ctx_size_caps_model_max_position_embeddings_and_kv_pages_for_head_and_worker() {
    const TRAINED_MAX_POS: usize = 1_048_576;
    const REQUESTED_CTX: usize = 8_192;
    const NUM_LAYERS: usize = 4;

    let _lock = FIT_OVERRIDE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _restore = FitOverrideRestoreGuard(None);

    let tmp = tempfile::tempdir().expect("tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: NUM_LAYERS,
        num_experts: 4,
        ..Default::default()
    };
    spec.create_in_dir(tmp.path()).expect("create tiny model");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)
        .expect("write tokenizer");

    let cfg_path = tmp.path().join(FILE_CONFIG_JSON);
    let mut cfg_val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cfg_path).expect("read config.json"))
            .expect("parse config.json");
    cfg_val["max_position_embeddings"] = serde_json::Value::from(TRAINED_MAX_POS as u64);
    std::fs::write(
        &cfg_path,
        serde_json::to_string_pretty(&cfg_val).expect("serialize config.json"),
    )
    .expect("write config.json");

    set_cli_fit_overrides(Some(CliFitOverrides {
        explicit_context: Some(REQUESTED_CTX),
        ..CliFitOverrides::default()
    }));

    // 1. Distributed `--layers 2..4` worker load strictly caps max_position_embeddings & kv_pages.
    let worker_mask = ActiveLayerMask::for_worker_range(2, NUM_LAYERS);
    let worker_engine = load_engine_with_slots_ondemand_and_layer_mask(
        tmp.path(),
        None,
        BackendKind::Cpu,
        true,
        None,
        false,
        worker_mask,
    )
    .expect("load worker engine with --ctx-size 8192");
    assert_eq!(
        worker_engine.model.config.max_position_embeddings,
        REQUESTED_CTX
    );
    assert_eq!(
        worker_engine.model.spec().dims.max_position_embeddings,
        REQUESTED_CTX
    );
    let worker_kv_tokens = worker_engine
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(worker_engine.policy.kv_pages.tokens_per_page());
    assert_eq!(worker_kv_tokens, REQUESTED_CTX);

    // 2. Distributed head load (`0..2` local, `2..4` remote) strictly caps max_position_embeddings & kv_pages.
    let head_mask = ActiveLayerMask::for_head_with_remote_ranges(NUM_LAYERS, &[(2, NUM_LAYERS)]);
    let head_engine = load_engine_with_slots_ondemand_and_layer_mask(
        tmp.path(),
        None,
        BackendKind::Cpu,
        true,
        None,
        false,
        head_mask,
    )
    .expect("load head engine with --ctx-size 8192");
    assert_eq!(
        head_engine.model.config.max_position_embeddings,
        REQUESTED_CTX
    );
    assert_eq!(
        head_engine.model.spec().dims.max_position_embeddings,
        REQUESTED_CTX
    );
    let head_kv_tokens = head_engine
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(head_engine.policy.kv_pages.tokens_per_page());
    assert_eq!(head_kv_tokens, REQUESTED_CTX);
    assert_eq!(last_load_context_len(), Some(REQUESTED_CTX));

    // 3. cap_model_max_position_embeddings never inflates above the trained max_position_embeddings.
    let mut small_cfg = flm_model::ModelConfig::from_json_str(
        &flm_testkit::TinyModelSpec::default().config_json_string(),
    )
    .expect("small cfg");
    small_cfg.max_position_embeddings = 2_048;
    let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let small_model = flm_model::model::Model::zeros(dev, &small_cfg);
    let non_inflated = cap_model_max_position_embeddings(small_model, REQUESTED_CTX);
    assert_eq!(non_inflated.config.max_position_embeddings, 2_048);
    assert_eq!(non_inflated.spec().dims.max_position_embeddings, 2_048);
}

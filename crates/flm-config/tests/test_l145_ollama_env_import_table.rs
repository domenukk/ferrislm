// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L145.B.2` (`docs/design/llama_cpp_parity_ecosystem.md` §7.3):
//! exhaustive 27-entry `OLLAMA_*` environment import table and `agent.toml` diff generation.
#![cfg(test)]

use std::sync::Arc;

use flm_config::{
    ConfigLayer, ConfigLoader, ConfigStore, DEFAULT_OLLAMA_IMPORT_PORT, MemoryConfigStore,
    OllamaEnvMapping, OllamaEnvTransform, OllamaEnvVar, import_ollama_env_from_map,
    import_ollama_env_into_loader,
};

#[test]
fn test_exhaustive_27_ollama_env_vars_mapping_table() {
    assert_eq!(OllamaEnvVar::ALL.len(), 27);

    let mut canonical_count = 0usize;
    let mut na_count = 0usize;

    for var in OllamaEnvVar::ALL {
        let env_name = var.env_name();
        assert!(env_name.starts_with("OLLAMA_"));
        assert_eq!(OllamaEnvVar::from_env_name(env_name), Some(var));

        // Exhaustive match over OllamaEnvVar without a wildcard arm: adding or changing a variant
        // forces an explicit update to this verification table.
        let expected = match var {
            OllamaEnvVar::OllamaHost => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "host",
                secondary_key: Some("port"),
                transform: OllamaEnvTransform::HostPort,
            },
            OllamaEnvVar::OllamaOrigins => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "cors_origins",
                secondary_key: None,
                transform: OllamaEnvTransform::CommaSeparatedList,
            },
            OllamaEnvVar::OllamaModels => OllamaEnvMapping::CanonicalKey {
                section: "",
                key: "models_dir",
                secondary_key: None,
                transform: OllamaEnvTransform::String,
            },
            OllamaEnvVar::OllamaContextLength => OllamaEnvMapping::CanonicalKey {
                section: "",
                key: "max_context",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaNumParallel => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "max_sessions",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaMaxQueue => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "max_queue_depth",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaKeepAlive => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "keep_alive",
                secondary_key: None,
                transform: OllamaEnvTransform::String,
            },
            OllamaEnvVar::OllamaMaxLoadedModels => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "max_loaded_models",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaKvCacheType => OllamaEnvMapping::CanonicalKey {
                section: "engine",
                key: "kv_cache_type",
                secondary_key: None,
                transform: OllamaEnvTransform::String,
            },
            OllamaEnvVar::OllamaFlashAttention => OllamaEnvMapping::NotApplicable {
                reason: "N/A: fused attention is always on",
            },
            OllamaEnvVar::OllamaSchedSpread => OllamaEnvMapping::CanonicalKey {
                section: "placement",
                key: "sched_spread",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaGpuOverhead => OllamaEnvMapping::CanonicalKey {
                section: "memory",
                key: "host_reserve_bytes",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaLoadTimeout => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "load_timeout",
                secondary_key: None,
                transform: OllamaEnvTransform::String,
            },
            OllamaEnvVar::OllamaNoprune => OllamaEnvMapping::CanonicalKey {
                section: "hub",
                key: "noprune",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaMaxTransferStreams => OllamaEnvMapping::CanonicalKey {
                section: "hub",
                key: "max_transfer_streams",
                secondary_key: None,
                transform: OllamaEnvTransform::Integer,
            },
            OllamaEnvVar::OllamaDebug => OllamaEnvMapping::CanonicalKey {
                section: "serve.logging",
                key: "level",
                secondary_key: None,
                transform: OllamaEnvTransform::DebugLogLevel,
            },
            OllamaEnvVar::OllamaDebugLogRequests => OllamaEnvMapping::CanonicalKey {
                section: "serve.logging",
                key: "inference_requests",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaVulkan => OllamaEnvMapping::CanonicalKey {
                section: "backends.local",
                key: "vulkan",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaIgpuEnable => OllamaEnvMapping::CanonicalKey {
                section: "backends.local",
                key: "igpu_enable",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaLlmLibrary => OllamaEnvMapping::CanonicalKey {
                section: "backends.local",
                key: "device_library",
                secondary_key: None,
                transform: OllamaEnvTransform::String,
            },
            OllamaEnvVar::OllamaAuth => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "require_auth",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaRemotes => OllamaEnvMapping::CanonicalKey {
                section: "routing",
                key: "remotes",
                secondary_key: None,
                transform: OllamaEnvTransform::CommaSeparatedList,
            },
            OllamaEnvVar::OllamaNoCloud => OllamaEnvMapping::CanonicalKey {
                section: "routing",
                key: "no_cloud",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaCreateRemote => OllamaEnvMapping::CanonicalKey {
                section: "serve",
                key: "create_remote",
                secondary_key: None,
                transform: OllamaEnvTransform::Bool,
            },
            OllamaEnvVar::OllamaNohistory
            | OllamaEnvVar::OllamaEditor
            | OllamaEnvVar::OllamaGoTemplate => OllamaEnvMapping::NotApplicable {
                reason: "N/A: CLI conveniences and template-engine choice",
            },
        };

        let actual = var.mapping();
        assert_eq!(actual, expected, "Mapping mismatch for {env_name}");

        match actual {
            OllamaEnvMapping::CanonicalKey { key, .. } => {
                assert_ne!(key, "");
                canonical_count += 1;
            }
            OllamaEnvMapping::NotApplicable { reason } => {
                assert!(reason.starts_with("N/A:"));
                na_count += 1;
            }
        }
    }

    assert_eq!(canonical_count, 23);
    assert_eq!(na_count, 4);
}

#[test]
fn test_import_ollama_env_from_map_translates_all_canonical_keys_and_records_skipped() {
    let env_vars = vec![
        ("OLLAMA_HOST", "http://0.0.0.0:11435"),
        (
            "OLLAMA_ORIGINS",
            "http://localhost:3000, https://app.example.com",
        ),
        ("OLLAMA_MODELS", "/var/lib/flm/models"),
        ("OLLAMA_CONTEXT_LENGTH", "32768"),
        ("OLLAMA_NUM_PARALLEL", "4"),
        ("OLLAMA_MAX_QUEUE", "128"),
        ("OLLAMA_KEEP_ALIVE", "10m"),
        ("OLLAMA_MAX_LOADED_MODELS", "3"),
        ("OLLAMA_KV_CACHE_TYPE", "q8_0"),
        ("OLLAMA_FLASH_ATTENTION", "1"),
        ("OLLAMA_SCHED_SPREAD", "true"),
        ("OLLAMA_GPU_OVERHEAD", "512MiB"),
        ("OLLAMA_LOAD_TIMEOUT", "15m"),
        ("OLLAMA_NOPRUNE", "1"),
        ("OLLAMA_MAX_TRANSFER_STREAMS", "8"),
        ("OLLAMA_DEBUG", "1"),
        ("OLLAMA_DEBUG_LOG_REQUESTS", "true"),
        ("OLLAMA_VULKAN", "1"),
        ("OLLAMA_IGPU_ENABLE", "false"),
        ("OLLAMA_LLM_LIBRARY", "cuda_v12"),
        ("OLLAMA_AUTH", "1"),
        ("OLLAMA_REMOTES", "node-a:11434,node-b:11434"),
        ("OLLAMA_NO_CLOUD", "true"),
        ("OLLAMA_CREATE_REMOTE", "0"),
        ("OLLAMA_NOHISTORY", "1"),
        ("OLLAMA_EDITOR", "vim"),
        ("OLLAMA_GO_TEMPLATE", "1"),
    ];

    let base_toml = "schema_version = 1\n";
    let report = import_ollama_env_from_map(base_toml, env_vars).expect("import should succeed");

    assert_eq!(report.applied.len(), 23);
    assert_eq!(report.skipped.len(), 4);
    assert!(report.unified_diff.contains("--- a/agent.toml"));
    assert!(report.unified_diff.contains("+++ b/agent.toml"));
    assert!(report.unified_diff.contains("+keep_alive = \"10m\""));

    let parsed: toml::Table =
        toml::from_str(&report.after_toml).expect("after_toml should be valid TOML");

    assert_eq!(
        parsed.get("models_dir").and_then(toml::Value::as_str),
        Some("/var/lib/flm/models")
    );
    assert_eq!(
        parsed.get("max_context").and_then(toml::Value::as_integer),
        Some(32768)
    );

    let serve = parsed
        .get("serve")
        .and_then(toml::Value::as_table)
        .expect("[serve] table must exist");
    assert_eq!(
        serve.get("host").and_then(toml::Value::as_str),
        Some("0.0.0.0")
    );
    assert_eq!(
        serve.get("port").and_then(toml::Value::as_integer),
        Some(11435)
    );
    assert_eq!(
        serve.get("max_sessions").and_then(toml::Value::as_integer),
        Some(4)
    );
    assert_eq!(
        serve
            .get("max_queue_depth")
            .and_then(toml::Value::as_integer),
        Some(128)
    );
    assert_eq!(
        serve.get("keep_alive").and_then(toml::Value::as_str),
        Some("10m")
    );
    assert_eq!(
        serve
            .get("max_loaded_models")
            .and_then(toml::Value::as_integer),
        Some(3)
    );
    assert_eq!(
        serve.get("load_timeout").and_then(toml::Value::as_str),
        Some("15m")
    );
    assert_eq!(
        serve.get("require_auth").and_then(toml::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        serve.get("create_remote").and_then(toml::Value::as_bool),
        Some(false)
    );

    let logging = serve
        .get("logging")
        .and_then(toml::Value::as_table)
        .expect("[serve.logging] table must exist");
    assert_eq!(
        logging.get("level").and_then(toml::Value::as_str),
        Some("debug")
    );
    assert_eq!(
        logging
            .get("inference_requests")
            .and_then(toml::Value::as_bool),
        Some(true)
    );

    let engine = parsed
        .get("engine")
        .and_then(toml::Value::as_table)
        .expect("[engine] table must exist");
    assert_eq!(
        engine.get("kv_cache_type").and_then(toml::Value::as_str),
        Some("q8_0")
    );

    let placement = parsed
        .get("placement")
        .and_then(toml::Value::as_table)
        .expect("[placement] table must exist");
    assert_eq!(
        placement.get("sched_spread").and_then(toml::Value::as_bool),
        Some(true)
    );

    let memory = parsed
        .get("memory")
        .and_then(toml::Value::as_table)
        .expect("[memory] table must exist");
    assert_eq!(
        memory
            .get("host_reserve_bytes")
            .and_then(toml::Value::as_integer),
        Some(512 * 1024 * 1024)
    );

    let hub = parsed
        .get("hub")
        .and_then(toml::Value::as_table)
        .expect("[hub] table must exist");
    assert_eq!(
        hub.get("noprune").and_then(toml::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        hub.get("max_transfer_streams")
            .and_then(toml::Value::as_integer),
        Some(8)
    );

    let backends_local = parsed
        .get("backends")
        .and_then(toml::Value::as_table)
        .and_then(|b| b.get("local"))
        .and_then(toml::Value::as_table)
        .expect("[backends.local] table must exist");
    assert_eq!(
        backends_local.get("vulkan").and_then(toml::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        backends_local
            .get("igpu_enable")
            .and_then(toml::Value::as_bool),
        Some(false)
    );
    assert_eq!(
        backends_local
            .get("device_library")
            .and_then(toml::Value::as_str),
        Some("cuda_v12")
    );

    let routing = parsed
        .get("routing")
        .and_then(toml::Value::as_table)
        .expect("[routing] table must exist");
    assert_eq!(
        routing.get("no_cloud").and_then(toml::Value::as_bool),
        Some(true)
    );
}

#[test]
fn test_import_ollama_env_into_loader_dry_run_vs_apply() {
    let store = Arc::new(MemoryConfigStore::new());
    let loader = ConfigLoader::with_store(store.clone()).with_custom_env(Some(Vec::new()));

    let env_vars = vec![
        ("OLLAMA_HOST", "0.0.0.0"),
        ("OLLAMA_KEEP_ALIVE", "5m"),
        ("OLLAMA_FLASH_ATTENTION", "1"),
    ];

    // Dry-run (apply = false) computes diff but does not write to store
    let dry_report =
        import_ollama_env_into_loader(&loader, env_vars.clone(), false).expect("dry-run import");
    assert_eq!(dry_report.applied.len(), 2);
    assert_eq!(dry_report.skipped.len(), 1);
    assert!(store.read(ConfigLayer::User).expect("read store").is_none());

    // Confirmed (apply = true) writes atomically to ConfigLayer::User
    let applied_report =
        import_ollama_env_into_loader(&loader, env_vars, true).expect("apply import");
    let persisted = store
        .read(ConfigLayer::User)
        .expect("read store")
        .expect("user layer must be written");
    assert_eq!(persisted.text, applied_report.after_toml);

    let parsed: toml::Table = toml::from_str(&persisted.text).expect("parse persisted TOML");
    let serve = parsed
        .get("serve")
        .and_then(toml::Value::as_table)
        .expect("[serve] table");
    assert_eq!(
        serve.get("host").and_then(toml::Value::as_str),
        Some("0.0.0.0")
    );
    assert_eq!(
        serve.get("port").and_then(toml::Value::as_integer),
        Some(DEFAULT_OLLAMA_IMPORT_PORT)
    );
    assert_eq!(
        serve.get("keep_alive").and_then(toml::Value::as_str),
        Some("5m")
    );
}

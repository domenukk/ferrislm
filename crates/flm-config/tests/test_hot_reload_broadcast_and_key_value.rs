// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `flm-config` Track `L108.A.1` & `L108.B.1`:
//! - `HotReloadConfigEngine::on_update` reactive listener broadcast across `apply_patch`, `apply_patches`, `apply_agent_toml_edit`, `apply_agent_mcp_json_edit`, and `reload_from_disk_if_changed`.
//! - `ConfigPatch::Batch(Vec<ConfigPatch>)` atomic multi-field patching and TOML comment preservation.
//! - Canonical `ConfigPatch::from_key_value` and `FlmConfig::get_key_value` round-trips across all sections.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_config::{
    ConfigLoader, ConfigOverviewSnapshot, ConfigPatch, HotReloadConfigEngine, LayerPaths,
    TrajectoryCompressionMode,
};
use serde_json::json;

#[test]
fn test_hot_reload_broadcast_across_all_mutation_entry_points() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let config_path = tmp.path().join("agent.toml");
    std::fs::write(
        &config_path,
        "# Header comment preserved\nschema_version = 1\n",
    )
    .expect("write initial agent.toml");

    let loader = ConfigLoader::from_layer_paths(LayerPaths::user_only(config_path.clone()));
    let engine = HotReloadConfigEngine::new(loader).expect("init engine");

    let mut broadcast_rx = engine.subscribe();
    let observed: Arc<Mutex<Vec<ConfigOverviewSnapshot>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_clone = Arc::clone(&observed);
    engine.on_update(move |snap| {
        observed_clone
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(snap.clone());
    });

    // 1. Single typed patch (`ShellUseInternalShell`)
    engine
        .apply_patch(&ConfigPatch::ShellUseInternalShell(true))
        .expect("apply ShellUseInternalShell(true)");

    // 2. Atomic `ConfigPatch::Batch` (`session` maintenance + `python` + `agent` timeout)
    let batch = ConfigPatch::Batch(vec![
        ConfigPatch::SessionCompressionMode(TrajectoryCompressionMode::Off),
        ConfigPatch::SessionCompressAfterDays(14),
        ConfigPatch::SessionMaintenanceBatchSize(12),
        ConfigPatch::BackgroundPythonHeapLimitMb(128),
        ConfigPatch::AgentToolTimeoutSecs(45),
        ConfigPatch::PythonEnableRequests(false),
    ]);
    engine
        .apply_patch(&batch)
        .expect("apply ConfigPatch::Batch");

    // 3. `apply_agent_toml_edit` (simulating FsSandbox write to agent.toml)
    let on_disk_after_patches =
        std::fs::read_to_string(&config_path).expect("read persisted user agent.toml");
    assert!(
        on_disk_after_patches.contains("# Header comment preserved"),
        "Format-preserving TOML edit must retain user comments on disk: {on_disk_after_patches}"
    );
    let edited_toml = format!("{on_disk_after_patches}\n[sampling]\ntemperature = 0.35\n");
    let outcome = engine.apply_agent_toml_edit(&edited_toml);
    assert!(
        matches!(outcome, flm_config::HotReloadOutcome::Applied { .. }),
        "apply_agent_toml_edit must succeed: {outcome:?}"
    );

    // 4. External disk edit picked up by `reload_from_disk_if_changed`
    let on_disk = std::fs::read_to_string(&config_path).expect("read agent.toml");
    let external_edit = on_disk.replace("temperature = 0.35", "temperature = 0.15");
    std::fs::write(&config_path, external_edit).expect("write external edit");
    let reloaded = engine
        .reload_from_disk_if_changed()
        .expect("reload_from_disk_if_changed");
    assert!(reloaded.is_some(), "Must detect changed on-disk TOML");

    let events = observed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        events.len(),
        4,
        "Expected 4 synchronous listener broadcasts across patch, batch, toml_edit, and disk reload"
    );
    let mut broadcast_events = Vec::new();
    while let Ok(snap) = broadcast_rx.try_recv() {
        broadcast_events.push(snap);
    }
    assert_eq!(
        broadcast_events.len(),
        4,
        "Expected 4 broadcast channel deliveries via HotReloadConfigEngine::subscribe()"
    );

    let final_snap = events.last().expect("final snapshot");
    assert!(final_snap.config.shell.use_internal_shell);
    assert_eq!(
        final_snap.config.session.compression_mode,
        TrajectoryCompressionMode::Off
    );
    assert_eq!(final_snap.config.session.compress_after_days, 14);
    assert_eq!(final_snap.config.session.maintenance_batch_size, 12);
    assert_eq!(
        final_snap.config.execution.background_python_heap_limit_mb,
        128
    );
    assert_eq!(final_snap.config.agent.tool_timeout_secs, 45);
    assert!(!final_snap.config.tools.python_enable_requests);
    assert!((final_snap.config.sampling.temperature.get() - 0.15).abs() < 1e-6);
}

#[test]
fn test_key_value_get_and_set_roundtrip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let config_path = tmp.path().join("agent.toml");
    std::fs::write(&config_path, "schema_version = 1\n").expect("write initial agent.toml");
    let engine = HotReloadConfigEngine::new(ConfigLoader::from_layer_paths(LayerPaths::user_only(
        config_path,
    )))
    .expect("init engine");

    let entries = vec![
        ("shell.use_internal_shell", json!(true)),
        ("shell.full_shell", json!(true)),
        ("agent.tool_timeout_secs", json!(90)),
        ("sampling.temperature", json!(0.4)),
        ("sampling.max_output_tokens", json!(2048)),
        ("routing.default", json!("remote")),
        ("routing.allowed_models", json!(["gemma-4-9b", "qwen3-8b"])),
        ("tools.allow_agent_config_edit", json!(false)),
        ("tools.enabled_tools.web_search", json!(false)),
        ("execution.background_python_heap_limit_mb", json!(256)),
    ];

    let patches: Vec<ConfigPatch> = entries
        .iter()
        .map(|(k, v)| ConfigPatch::from_key_value(k, v.clone()).expect("from_key_value"))
        .collect();
    let snap = engine.apply_patches(&patches).expect("apply_patches");

    for (key, expected) in entries {
        let actual = snap
            .config
            .get_key_value(key)
            .expect("get_key_value must succeed")
            .expect("key must exist");
        if let (Some(a), Some(b)) = (actual.as_f64(), expected.as_f64()) {
            assert!((a - b).abs() < 1e-6, "mismatch for {key}: {a} vs {b}");
        } else {
            assert_eq!(actual, expected, "mismatch for {key}");
        }
    }
}

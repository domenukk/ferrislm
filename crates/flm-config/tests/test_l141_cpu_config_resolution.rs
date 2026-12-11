// verification-level: V5
//! Acceptance tests for Track `L141.A.2`: `[cpu]` configuration table, precedence resolution,
//! provenance tracking, CLI overrides, and strict rejection of legacy `FLM_CPU_THREADS`.
//!
//! Verifies:
//! - File, flag and default precedence resolve to one value with provenance;
//! - A set `FLM_CPU_THREADS` is a hard error naming `[cpu] threads`;
//! - Gate R: Any attempt to read `FLM_CPU_THREADS` as a valid configuration or not erroring
//!   when it is present causes test assertion failure.
#![cfg(test)]

use std::{fs, sync::Mutex};

use flm_config::{
    ConfigError, ConfigLayer, ConfigLoader, LayerPaths,
    schema::{CpuConfig, CpuPriority},
};
use tempfile::tempdir;

static ENV_MUTEX: Mutex<()> = Mutex::new(());

struct EnvGuard<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    key: &'static str,
}

impl EnvGuard<'_> {
    fn set(key: &'static str, val: &str) -> Self {
        let guard = match ENV_MUTEX.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        // SAFETY: Serialized by process-wide `ENV_MUTEX` in this integration test binary.
        unsafe { std::env::set_var(key, val) };
        Self { _guard: guard, key }
    }
}

impl Drop for EnvGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: Serialized by process-wide `ENV_MUTEX` held in `self._guard`.
        unsafe { std::env::remove_var(self.key) };
    }
}

fn clear_flm_cpu_threads_locked() {
    // SAFETY: Caller holds `ENV_MUTEX` guard.
    unsafe { std::env::remove_var("FLM_CPU_THREADS") };
}

#[test]
fn test_cpu_default_precedence_and_provenance() {
    let _lock = match ENV_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_flm_cpu_threads_locked();

    let loader = ConfigLoader::from_layer_paths(LayerPaths::default()).with_env_prefix(None);
    let resolved = loader
        .load()
        .expect("default configuration should load cleanly");

    // Defaults in CpuConfig
    assert_eq!(resolved.config.cpu.threads, None);
    assert_eq!(resolved.config.cpu.threads_batch, None);
    assert_eq!(resolved.config.cpu.poll_us, None);
    assert_eq!(resolved.config.cpu.affinity.len(), 0);
    assert_eq!(resolved.config.cpu.priority, CpuPriority::Normal);

    // Provenance for defaults must resolve to Default layer
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads"),
        ConfigLayer::Default
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::Default
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.poll_us"),
        ConfigLayer::Default
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.affinity"),
        ConfigLayer::Default
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.priority"),
        ConfigLayer::Default
    );
}

#[test]
fn test_cpu_file_layer_resolution_and_provenance() {
    let _lock = match ENV_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_flm_cpu_threads_locked();

    let temp = tempdir().expect("create tempdir");
    let user_file = temp.path().join("user.toml");

    fs::write(
        &user_file,
        r#"
schema_version = 1
[cpu]
threads = 4
threads_batch = 8
poll_us = 100
affinity = [0, 1, 2, 3]
priority = "high"
"#,
    )
    .expect("write user.toml");

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: None,
        user: Some(user_file),
        workspace: None,
    })
    .with_env_prefix(None);

    let resolved = loader.load().expect("load file configuration");

    assert_eq!(resolved.config.cpu.threads, Some(4));
    assert_eq!(resolved.config.cpu.threads_batch, Some(8));
    assert_eq!(resolved.config.cpu.poll_us, Some(100));
    assert_eq!(resolved.config.cpu.affinity, vec![0, 1, 2, 3]);
    assert_eq!(resolved.config.cpu.priority, CpuPriority::High);

    assert_eq!(
        resolved.provenance.layer_for("cpu.threads"),
        ConfigLayer::User
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::User
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.poll_us"),
        ConfigLayer::User
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.affinity"),
        ConfigLayer::User
    );
    assert_eq!(
        resolved.provenance.layer_for("cpu.priority"),
        ConfigLayer::User
    );
}

#[test]
fn test_cpu_flag_overrides_file_and_default_precedence() {
    let _lock = match ENV_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_flm_cpu_threads_locked();

    let temp = tempdir().expect("create tempdir");
    let user_file = temp.path().join("user.toml");

    // File sets threads=4 and threads_batch=8
    fs::write(
        &user_file,
        r#"
schema_version = 1
[cpu]
threads = 4
threads_batch = 8
poll_us = 50
affinity = [1, 2]
priority = "normal"
"#,
    )
    .expect("write user.toml");

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: None,
        user: Some(user_file),
        workspace: None,
    })
    .with_env_prefix(None);

    let mut resolved = loader.load().expect("load configuration");

    // Prior to CLI flag overrides:
    assert_eq!(resolved.config.cpu.threads, Some(4));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads"),
        ConfigLayer::User
    );
    assert_eq!(resolved.config.cpu.threads_batch, Some(8));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::User
    );

    // Apply CLI override for `--threads 16`:
    resolved.apply_cpu_cli_overrides(Some(16), None);

    // `--threads` has overridden the file value and recorded CliFlag provenance:
    assert_eq!(resolved.config.cpu.threads, Some(16));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads"),
        ConfigLayer::CliFlag
    );

    // `--threads-batch` remains untouched from User file:
    assert_eq!(resolved.config.cpu.threads_batch, Some(8));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::User
    );

    // Now apply CLI override for `--threads-batch 32`:
    resolved.apply_cpu_cli_overrides(None, Some(32));

    assert_eq!(resolved.config.cpu.threads_batch, Some(32));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::CliFlag
    );

    // Other settings (poll_us, affinity, priority) still retain their file values and provenance:
    assert_eq!(resolved.config.cpu.poll_us, Some(50));
    assert_eq!(
        resolved.provenance.layer_for("cpu.poll_us"),
        ConfigLayer::User
    );
    assert_eq!(resolved.config.cpu.affinity, vec![1, 2]);
    assert_eq!(
        resolved.provenance.layer_for("cpu.affinity"),
        ConfigLayer::User
    );
    assert_eq!(resolved.config.cpu.priority, CpuPriority::Normal);
    assert_eq!(
        resolved.provenance.layer_for("cpu.priority"),
        ConfigLayer::User
    );
}

#[test]
fn test_system_and_user_layer_precedence_merge_for_cpu() {
    let _lock = match ENV_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_flm_cpu_threads_locked();

    let temp = tempdir().expect("create tempdir");
    let system_file = temp.path().join("system.toml");
    let user_file = temp.path().join("user.toml");

    fs::write(
        &system_file,
        r#"
schema_version = 1
[cpu]
threads = 2
threads_batch = 4
poll_us = 20
priority = "normal"
"#,
    )
    .expect("write system.toml");

    fs::write(
        &user_file,
        r#"
schema_version = 1
[cpu]
threads = 6
priority = "high"
"#,
    )
    .expect("write user.toml");

    let loader = ConfigLoader::from_layer_paths(LayerPaths {
        system: Some(system_file),
        user: Some(user_file),
        workspace: None,
    })
    .with_env_prefix(None);

    let resolved = loader.load().expect("load layered configuration");

    // Overridden by user:
    assert_eq!(resolved.config.cpu.threads, Some(6));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads"),
        ConfigLayer::User
    );
    assert_eq!(resolved.config.cpu.priority, CpuPriority::High);
    assert_eq!(
        resolved.provenance.layer_for("cpu.priority"),
        ConfigLayer::User
    );

    // Inherited from system:
    assert_eq!(resolved.config.cpu.threads_batch, Some(4));
    assert_eq!(
        resolved.provenance.layer_for("cpu.threads_batch"),
        ConfigLayer::System
    );
    assert_eq!(resolved.config.cpu.poll_us, Some(20));
    assert_eq!(
        resolved.provenance.layer_for("cpu.poll_us"),
        ConfigLayer::System
    );
}

#[test]
fn test_legacy_flm_cpu_threads_env_var_is_hard_error_naming_cpu_threads() {
    let _env = EnvGuard::set("FLM_CPU_THREADS", "4");

    let loader = ConfigLoader::from_layer_paths(LayerPaths::default()).with_env_prefix(None);
    let err = loader
        .load()
        .expect_err("FLM_CPU_THREADS must cause a hard error at startup / load time");

    let err_msg = err.to_string();
    assert!(
        err_msg.contains("FLM_CPU_THREADS"),
        "Error must explicitly name legacy env var FLM_CPU_THREADS: {err_msg}"
    );
    assert!(
        err_msg.contains("[cpu] threads"),
        "Error must explicitly name replacement [cpu] threads: {err_msg}"
    );

    match err {
        ConfigError::LegacyEnvVarSet {
            legacy_var,
            replacement_var,
        } => {
            assert_eq!(legacy_var, "FLM_CPU_THREADS");
            assert_eq!(replacement_var, "[cpu] threads");
        }
        other => panic!("Expected ConfigError::LegacyEnvVarSet, got: {other:?}"),
    }
}

#[test]
fn test_gate_r_flm_cpu_threads_reintroduction_fails() {
    let _env = EnvGuard::set("FLM_CPU_THREADS", "8");

    // Gate R: Verify that reading FLM_CPU_THREADS or failing to error on it causes assertion failure
    let direct_check = flm_config::loader::check_flm_cpu_threads_env();
    assert!(
        direct_check.is_err(),
        "Gate R failure: check_flm_cpu_threads_env did not error when FLM_CPU_THREADS was set"
    );

    // Validation on CpuConfig must fail
    let cpu_cfg = CpuConfig::default();
    assert!(
        cpu_cfg.validate().is_err(),
        "Gate R failure: CpuConfig::validate did not error when FLM_CPU_THREADS was set"
    );

    let err = cpu_cfg.validate().expect_err("must error");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("FLM_CPU_THREADS") && err_msg.contains("[cpu] threads"),
        "Gate R error message must name both FLM_CPU_THREADS and [cpu] threads: {err_msg}"
    );
}

#[test]
fn test_cpu_config_validation_rejects_zero_threads() {
    let _lock = match ENV_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    clear_flm_cpu_threads_locked();

    let zero_threads = CpuConfig {
        threads: Some(0),
        ..Default::default()
    };
    assert!(
        zero_threads.validate().is_err(),
        "threads = 0 must fail validation"
    );

    let zero_batch = CpuConfig {
        threads_batch: Some(0),
        ..Default::default()
    };
    assert!(
        zero_batch.validate().is_err(),
        "threads_batch = 0 must fail validation"
    );
}

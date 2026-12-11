// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L73.C.3`:
//! Distinct Background Service RAM Allowance (`[execution].background_service_ram_limit_mb`),
//! zero-weight headless worker startup, monty heap bounding, `onTrimMemory` handling,
//! and background subagent admission routing.
#![cfg(test)]

use flm_chat::{
    BackgroundRamAllowanceExceeded, BackgroundServiceError, BackgroundSubagentFootprint,
    BackgroundSubagentRoute, MAX_PURE_BACKGROUND_PROCESS_ALLOC_BYTES,
    init_headless_background_worker,
};
use flm_config::{ConfigPatch, FlmConfig, RamBudgetClass, RemoteBackendConfig};

#[tokio::test]
async fn test_headless_background_worker_zero_weight_startup_and_execution() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let config = FlmConfig::default();

    let worker = Box::pin(init_headless_background_worker(temp_dir.path(), config))
        .await
        .expect("init headless background worker");

    assert_eq!(worker.budget_class(), RamBudgetClass::BackgroundService);
    assert_eq!(worker.model_weights_mapped_bytes(), 0);
    assert_eq!(worker.slot_pool_buffers_allocated(), 0);
    assert_eq!(worker.background_service_ram_limit_mb(), 256);
    assert_eq!(
        worker.background_python_heap_limit_bytes(),
        32 * 1024 * 1024
    );

    let script = r#"
total = sum(i * 2 for i in range(1000))
print(f"CALCULATED_TOTAL:{total}")
"#;

    let (result, metrics) = worker
        .execute_background_python_script(script)
        .await
        .expect("execute background script");

    assert!(result.stdout.contains("CALCULATED_TOTAL:999000"));
    assert_eq!(metrics.budget_class, RamBudgetClass::BackgroundService);
    assert_eq!(metrics.model_weights_mapped_bytes, 0);
    assert_eq!(metrics.slot_pool_buffers_allocated, 0);
    assert!(metrics.total_process_allocation_bytes <= MAX_PURE_BACKGROUND_PROCESS_ALLOC_BYTES);
}

#[tokio::test]
async fn test_background_worker_monty_heap_cap_and_on_trim_memory_eviction() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let config = FlmConfig::default();

    let worker = Box::pin(init_headless_background_worker(temp_dir.path(), config))
        .await
        .expect("init headless background worker");

    // 1. Simulate OS low-memory signal (onTrimMemory)
    worker.on_trim_memory();
    let err = worker
        .execute_background_python_script("x = 42\nprint(x)")
        .await
        .expect_err("should abort on trim memory");

    match err {
        BackgroundServiceError::BackgroundMemoryLimitExceeded(limit_err) => {
            assert!(limit_err.triggered_by_trim_memory);
            assert_eq!(
                limit_err.limit_bytes,
                worker.background_python_heap_limit_bytes()
            );
        }
        other => panic!("expected BackgroundMemoryLimitExceeded, got: {other:?}"),
    }

    worker.clear_trim_memory();

    // 2. Runaway script trying to exceed 32 MiB heap limit
    let runaway_script = r#"
data = "a" * (40 * 1024 * 1024)
"#;
    let runaway_err = worker
        .execute_background_python_script(runaway_script)
        .await
        .expect_err("should fail when exceeding heap limit");

    match runaway_err {
        BackgroundServiceError::BackgroundMemoryLimitExceeded(limit_err) => {
            assert_eq!(
                limit_err.limit_bytes,
                worker.background_python_heap_limit_bytes()
            );
        }
        other => panic!("expected BackgroundMemoryLimitExceeded, got: {other:?}"),
    }
}

#[tokio::test]
async fn test_background_subagent_admission_routing_and_config_patches() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let mut config = FlmConfig::default();
    config.backends.remote.push(RemoteBackendConfig {
        id: "cloud-flagship".to_owned(),
        endpoint: "https://api.ferrislm.ai/v1".to_owned(),
        api_key_ref: None,
        models: vec!["ferris-large".to_owned()],
        max_concurrent_runs: Some(2),
        ..Default::default()
    });

    let mut worker = Box::pin(init_headless_background_worker(temp_dir.path(), config))
        .await
        .expect("init headless background worker");

    // Case A: Pure Python turn without subagent
    let route_a = worker
        .evaluate_subagent_admission(
            false,
            BackgroundSubagentFootprint {
                weights_resident_mb: 800,
                kv_cache_mb: 100,
                staging_mb: 20,
            },
        )
        .expect("admission check");
    assert_eq!(route_a, BackgroundSubagentRoute::ZeroWeightPythonOnly);

    // Case B: Local model fitting within default 256 MiB background allowance (e.g. 150 MiB)
    let small_footprint = BackgroundSubagentFootprint {
        weights_resident_mb: 100,
        kv_cache_mb: 40,
        staging_mb: 10,
    };
    let route_b = worker
        .evaluate_subagent_admission(true, small_footprint)
        .expect("admission check");
    assert_eq!(
        route_b,
        BackgroundSubagentRoute::LocalModel {
            required_mb: 150,
            limit_mb: 256,
        }
    );

    // Case C: Heavy local model (920 MiB > 256 MiB) with remote backend configured -> routes remote
    let large_footprint = BackgroundSubagentFootprint {
        weights_resident_mb: 800,
        kv_cache_mb: 100,
        staging_mb: 20,
    };
    let route_c = worker
        .evaluate_subagent_admission(true, large_footprint)
        .expect("admission check");
    assert_eq!(
        route_c,
        BackgroundSubagentRoute::RemoteBackend {
            backend_id: "cloud-flagship".to_owned(),
            required_mb: 920,
            limit_mb: 256,
        }
    );

    // Case D: Heavy local model with NO remote backend -> fails fast with BackgroundRamAllowanceExceeded
    let mut no_remote_cfg = FlmConfig::default();
    no_remote_cfg.backends.remote.clear();
    let worker_no_remote = Box::pin(init_headless_background_worker(
        temp_dir.path().join("sub2"),
        no_remote_cfg,
    ))
    .await
    .expect("init worker no remote");

    let err_d = worker_no_remote
        .evaluate_subagent_admission(true, large_footprint)
        .expect_err("should exceed background ram allowance");

    assert_eq!(
        err_d,
        BackgroundServiceError::BackgroundRamAllowanceExceeded(BackgroundRamAllowanceExceeded {
            required_mb: 920,
            limit_mb: 256,
        })
    );

    // Case E: Config patches dynamically adjusting background allowances
    worker
        .apply_config_patch(&ConfigPatch::BackgroundServiceRamLimitMb(1024))
        .expect("patch background service limit");
    assert_eq!(worker.background_service_ram_limit_mb(), 1024);

    worker
        .apply_config_patch(&ConfigPatch::BackgroundPythonHeapLimitMb(64))
        .expect("patch python heap limit");
    assert_eq!(
        worker.background_python_heap_limit_bytes(),
        64 * 1024 * 1024
    );

    // Now large_footprint (920 MiB) fits within patched 1024 MiB limit!
    let route_e = worker
        .evaluate_subagent_admission(true, large_footprint)
        .expect("admission check after patch");
    assert_eq!(
        route_e,
        BackgroundSubagentRoute::LocalModel {
            required_mb: 920,
            limit_mb: 1024,
        }
    );
}

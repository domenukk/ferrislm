// verification-level: V5
//! Acceptance test for L80.C.1: Engine memory configuration reaches planner.
//!
//! Asserts that:
//! 1. An over-capacity `[memory] expert_cache_max_bytes` makes `Engine::load` return
//!    `ConfigError::MemoryBudgetExceedsDevice`.
//! 2. A legal value changes `engine.stream_options.slots`.
#![cfg(test)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::policy::ConfigError;
use flm_engine::Engine;
use gpu_compute::vulkan::Context;

const MODEL_REL_PATH: &str = "../../models/edge0-8b";
const OVER_CAPACITY_TOML: &str = r"
[memory]
expert_cache_max_bytes = 1000000000000000000
";
const LEGAL_TOML: &str = r"
[memory]
expert_cache_max_bytes = 67108864
";
const FLM_TOML_FILENAME: &str = "flm.toml";

#[test]
fn test_memory_config_reaches_engine() {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(MODEL_REL_PATH);
    if !model_dir.exists() || !model_dir.join("model.safetensors").exists() {
        tracing::warn!(
            "Model directory not found at {:?}; skipping test",
            model_dir
        );
        return;
    }

    let ctx: Arc<dyn gpu_compute::ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Vulkan device context not available: {err}; skipping test");
            return;
        }
    };

    // Baseline load without explicit memory config
    let baseline_engine =
        Engine::load(Arc::clone(&ctx), &model_dir).expect("Baseline Engine::load must succeed");
    let baseline_slots = baseline_engine.stream_options().slots;

    // 1. Over-capacity expert_cache_max_bytes in model dir must fail with ConfigError::MemoryBudgetExceedsDevice
    let temp_over = tempfile::tempdir().expect("tempdir creation must succeed");
    setup_model_symlinks(&model_dir, temp_over.path());
    std::fs::write(temp_over.path().join(FLM_TOML_FILENAME), OVER_CAPACITY_TOML)
        .expect("write over-capacity flm.toml must succeed");

    let over_result = Engine::load(Arc::clone(&ctx), temp_over.path());
    match over_result {
        Err(err) => {
            let config_err = err
                .as_config_error()
                .expect("Engine::load under over-capacity config must return ConfigError");
            assert!(
                matches!(config_err, ConfigError::MemoryBudgetExceedsDevice { .. }),
                "Expected MemoryBudgetExceedsDevice, got {config_err:?}"
            );
        }
        Ok(_) => panic!("Engine::load with over-capacity budget must fail"),
    }

    // 2. Legal expert_cache_max_bytes in model dir changes stream_options.slots
    let temp_legal = tempfile::tempdir().expect("tempdir creation must succeed");
    setup_model_symlinks(&model_dir, temp_legal.path());
    std::fs::write(temp_legal.path().join(FLM_TOML_FILENAME), LEGAL_TOML)
        .expect("write legal flm.toml must succeed");

    let legal_engine = Engine::load(ctx, temp_legal.path())
        .expect("Engine::load with legal memory config must succeed");
    let legal_slots = legal_engine.stream_options().slots;

    assert_ne!(
        legal_slots, baseline_slots,
        "Legal expert_cache_max_bytes must change stream_options().slots from baseline ({baseline_slots})"
    );
}

fn setup_model_symlinks(src_dir: &Path, target_dir: &Path) {
    for entry in std::fs::read_dir(src_dir).expect("read src_dir") {
        let entry = entry.expect("dir entry");
        let file_name = entry.file_name();
        let target_file = target_dir.join(&file_name);
        #[cfg(unix)]
        std::os::unix::fs::symlink(entry.path(), target_file).expect("symlink entry");
        #[cfg(not(unix))]
        assert!(
            std::fs::copy(entry.path(), target_file).expect("copy entry") > 0,
            "copied file must be non-empty"
        );
    }
}

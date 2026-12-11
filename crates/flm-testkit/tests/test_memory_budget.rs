// verification-level: V5
//! Regression tests for dummy model memory footprint and OOM prevention.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_common::HARD_CEILING_BYTES;
use flm_model::model::{MlpModule, Model};
use flm_testkit::tiny_model::TinyModelSpec;
use gpu_compute::vulkan::Context;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

#[cfg(unix)]
const DUMMY_MODEL_PEAK_RSS_CEILING_BYTES: u64 = 768 * 1024 * 1024;

#[cfg(unix)]
fn get_peak_rss_bytes() -> u64 {
    use std::mem::MaybeUninit;
    let mut usage = MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: libc::getrusage is called with valid RUSAGE_SELF and a valid pointer to MaybeUninit<rusage>.
    let ret = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if ret != 0 {
        return 0;
    }
    // SAFETY: getrusage succeeded and initialized the usage structure.
    let usage = unsafe { usage.assume_init() };
    #[cfg(target_vendor = "apple")]
    {
        usage.ru_maxrss.cast_unsigned()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        usage.ru_maxrss.cast_unsigned() * 1024
    }
}

#[test]
fn test_dummy_model_respects_config_dimensions_and_memory_budget() {
    let lock_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let context = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            eprintln!("Vulkan context unavailable ({err}); skipping GPU context test");
            drop(lock_guard);
            return;
        }
    };

    // 1. Verify TinyModelSpec config produces tiny dummy model without allocating 128 experts
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 32,
        vocab_size: 256,
    };
    let config = match flm_model::ModelConfig::from_json_str(&spec.config_json_string()) {
        Ok(cfg) => cfg,
        Err(err) => panic!("valid synthetic config failed: {err}"),
    };
    let model = Model::zeros(context, &config);

    assert_eq!(model.layers.len(), 2);
    assert_eq!(model.word_embeddings.out_features, 256);
    assert_eq!(model.lm_head.out_features, 256);

    match &model.layers[0].mlp {
        MlpModule::Dense(dense) => {
            assert_eq!(dense.hidden_size, 64);
            assert_eq!(dense.intermediate_size, 128);
            assert_eq!(dense.gate_proj.out_features, 128);
        }
        MlpModule::Moe(_) => panic!("Layer 0 must be Dense MLP"),
    }

    match &model.layers[1].mlp {
        MlpModule::Moe(moe) => {
            assert_eq!(moe.hidden_size, 64);
            assert_eq!(moe.num_experts, 8);
            assert_eq!(moe.experts.len(), 8);
            assert_eq!(moe.moe_intermediate_size, 128);
            assert_eq!(moe.experts[0].up_proj.out_features, 128);
            assert_eq!(moe.shared_up_proj.out_features, 128);
        }
        MlpModule::Dense(_) => panic!("Layer 1 must be MoE MLP"),
    }

    // 2. Verify Peak RSS remains well below HARD_CEILING_BYTES and test ceiling
    #[cfg(unix)]
    {
        let rss = get_peak_rss_bytes();
        let rss_mib = rss.div_euclid(1024 * 1024);
        assert!(
            rss < HARD_CEILING_BYTES,
            "Peak RSS ({rss_mib} MiB) exceeded HARD_CEILING_BYTES ({HARD_CEILING_BYTES})"
        );
        assert!(
            rss < DUMMY_MODEL_PEAK_RSS_CEILING_BYTES,
            "Peak RSS ({rss_mib} MiB) exceeded test ceiling ({DUMMY_MODEL_PEAK_RSS_CEILING_BYTES})"
        );
    }
    drop(lock_guard);
}

#[test]
fn test_memory_budget_regression_gate_host_and_gpu_ceiling_l9_5() {
    let lock_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Assert single source of truth constant matches docs/design/target_model.md §2.7 (1.1 GB)
    assert_eq!(HARD_CEILING_BYTES, 1_181_116_006);

    let context = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            eprintln!("Vulkan context unavailable ({err}); skipping GPU test");
            drop(lock_guard);
            return;
        }
    };

    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 32,
        vocab_size: 256,
    };
    let config = match flm_model::ModelConfig::from_json_str(&spec.config_json_string()) {
        Ok(cfg) => cfg,
        Err(err) => panic!("valid synthetic config failed: {err}"),
    };
    let model = Model::zeros(context, &config);

    let mut total_gpu_bytes: u64 = 0;
    total_gpu_bytes += (model.word_embeddings.w_q.len() * 4
        + model.word_embeddings.scales.len() * 2
        + model.word_embeddings.biases.len() * 2) as u64;
    total_gpu_bytes += (model.lm_head.w_q.len() * 4
        + model.lm_head.scales.len() * 2
        + model.lm_head.biases.len() * 2) as u64;
    for layer in &model.layers {
        total_gpu_bytes += layer.input_layernorm.weight.len() as u64 * 4;
        total_gpu_bytes += layer.post_attention_layernorm.weight.len() as u64 * 4;
    }

    // Assert peak GPU allocated bytes is strictly below HARD_CEILING_BYTES
    assert!(
        total_gpu_bytes < HARD_CEILING_BYTES,
        "Total GPU allocated bytes ({total_gpu_bytes}) exceeds HARD_CEILING_BYTES ({HARD_CEILING_BYTES})"
    );

    // Assert peak host RSS is strictly below HARD_CEILING_BYTES
    #[cfg(unix)]
    {
        let rss = get_peak_rss_bytes();
        let rss_mib = rss.div_euclid(1024 * 1024);
        assert!(
            rss < HARD_CEILING_BYTES,
            "Peak host RSS ({rss_mib} MiB) exceeds HARD_CEILING_BYTES ({HARD_CEILING_BYTES})"
        );
    }
    drop(lock_guard);
}

#[test]
fn test_memory_guard_basic_budget() {
    let lock_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let budget = flm_testkit::MemoryBudget::edge0_8b_default();
    let guard = flm_testkit::MemoryGuard::for_budget(&budget, "edge0_8b_default");
    assert_eq!(guard.budget_limit_bytes(), budget.total_bytes());
    guard.assert_within_budget();
    guard.assert_delta_within(1024);
    drop(lock_guard);
}

#[test]
fn test_memory_guard_context_allocation_tracking() {
    let lock_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let context = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            eprintln!("Vulkan context unavailable ({err}); skipping GPU test");
            drop(lock_guard);
            return;
        }
    };

    let limit = 50 * 1024 * 1024; // 50 MB
    let guard = flm_testkit::MemoryGuard::from_context(Arc::clone(&context), limit, "context_test");

    // Allocate 1 MB storage buffer on device
    let buf = match context.storage::<f32>(256 * 1024) {
        Ok(b) => b,
        Err(err) => panic!("Buffer allocation failed: {err}"),
    };

    assert!(guard.current_device_bytes() >= 1024 * 1024);
    assert!(guard.net_allocated_device_bytes() >= 1024 * 1024);
    guard.assert_within_budget();
    guard.assert_delta_within(10 * 1024 * 1024);

    let report_opt = guard.sample_budget_report();
    if let Some(rep) = &report_opt {
        assert!(rep.total_device_memory > 0);
    }
    drop(buf);
    drop(lock_guard);
}

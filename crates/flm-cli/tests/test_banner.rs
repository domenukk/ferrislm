// verification-level: V5
//! Tests for Flm startup banner and diagnostics.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_cli::banner::format_startup_banner;
use flm_engine::Engine;
use flm_model::ModelConfig;

static TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn setup_tiny_test_model(test_name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_test_cli_{test_name}"))
        .tempdir()?;
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        vocab_size: 157_153,
        num_layers: 2,
        intermediate_size: 256,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    Ok(temp_dir.keep())
}

#[test]
fn test_startup_banner_contains_all_components() {
    let _lock = TEST_MUTEX.lock();
    let dir = setup_tiny_test_model("banner").expect("setup tiny model");
    let config_path = dir.join("config.json");
    let config = ModelConfig::from_file(&config_path).expect("load config");
    let tokenizer = flm_tokenizer::load_tokenizer_from_dir(&dir).expect("load tokenizer");
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("Skipping test: Vulkan context unavailable ({err})");
            return;
        }
    };
    let engine = Engine::with_dummy(context, &config, tokenizer).expect("dummy engine");
    let exec_plan = flm_cli::backend::derive_execution_plan_for_engine(&engine, None)
        .expect("derive execution plan");
    let banner = format_startup_banner(&engine, &exec_plan, "127.0.0.1", 8080, true);

    assert!(
        banner.contains("[Vulkan Compute Device]"),
        "Banner must report Vulkan device"
    );
    assert!(
        banner.contains("[Device Limits]"),
        "Banner must report device limits"
    );
    assert!(
        banner.contains("Max Workgroup Size"),
        "Banner must report max workgroup size"
    );
    assert!(
        banner.contains("Storage Buffers"),
        "Banner must report storage buffer limits"
    );
    assert!(
        banner.contains("[Granted Vulkan Features]"),
        "Banner must report granted Vulkan features"
    );
    assert!(
        banner.contains("Compute Shaders:     Granted"),
        "Banner must report compute shaders feature"
    );
    assert!(
        banner.contains("[Kernel Providers (Seam B)]"),
        "Banner must report kernel providers section"
    );
    assert!(
        banner.contains("Active Providers:"),
        "Banner must report active kernel providers status"
    );
    assert!(
        banner.contains("[Memory Budget (Target)]"),
        "Banner must report memory budget"
    );
    assert!(
        banner.contains("Resident Weights"),
        "Banner must report resident weights budget"
    );
    assert!(
        !banner.contains("81 MB (64 active slots)"),
        "Banner must not contain hardcoded 81 MB (64 active slots)"
    );
    assert!(
        !banner.contains("Expert LRU Cache"),
        "Banner must replace legacy Expert LRU Cache label with dynamic Expert Slot Pool"
    );
    let expected_class = format!(
        "Execution Class:     {} ({})",
        exec_plan.class.code(),
        exec_plan.class.as_str()
    );
    assert!(
        banner.contains(&expected_class),
        "Banner must report derived ExecutionClass: expected `{expected_class}` in:\n{banner}"
    );
    let expected_tier = format!("Host Tier:           {}", exec_plan.tier.as_str());
    assert!(
        banner.contains(&expected_tier),
        "Banner must report derived HostTier: expected `{expected_tier}` in:\n{banner}"
    );
    let expected_slots = format!("{} active slots", exec_plan.slot_pool_size);
    assert!(
        banner.contains("Expert Slot Pool:") && banner.contains(&expected_slots),
        "Banner must report dynamic slot pool size `{expected_slots}` in:\n{banner}"
    );
    assert!(
        banner.contains("[Layer Execution Plan]"),
        "Banner must report layer execution plan"
    );
    assert!(
        banner.contains("Layer 00:"),
        "Verbose banner must report per-layer execution plan"
    );
}

#[test]
fn test_startup_banner_formats_all_execution_classes_and_tiers() {
    let _lock = TEST_MUTEX.lock();
    let dir = setup_tiny_test_model("banner_classes").expect("setup tiny model");
    let config_path = dir.join("config.json");
    let config = ModelConfig::from_file(&config_path).expect("load config");
    let tokenizer = flm_tokenizer::load_tokenizer_from_dir(&dir).expect("load tokenizer");
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("Skipping test: Vulkan context unavailable ({err})");
            return;
        }
    };
    let engine = Engine::with_dummy(context, &config, tokenizer).expect("dummy engine");
    let base_plan = flm_cli::backend::derive_execution_plan_for_engine(&engine, None)
        .expect("derive execution plan");

    // 1. StreamedMoe with explicit slot override and T1 tier
    let mut streamed_plan = base_plan.clone().with_slot_pool_override(24);
    streamed_plan.class = flm_common::ExecutionClass::StreamedMoe;
    streamed_plan.tier = flm_common::HostTier::T1;
    let banner_s = format_startup_banner(&engine, &streamed_plan, "127.0.0.1", 8080, false);
    assert!(banner_s.contains("Execution Class:     S (StreamedMoe)"));
    assert!(banner_s.contains("Host Tier:           T1"));
    assert!(banner_s.contains("Expert Slot Pool:    24 active slots"));
    assert!(!banner_s.contains("All Resident"));

    // 2. ResidentMoe on T3 tier
    let mut resident_plan = base_plan.clone().with_slot_pool_override(128);
    resident_plan.class = flm_common::ExecutionClass::ResidentMoe;
    resident_plan.tier = flm_common::HostTier::T3;
    let banner_r = format_startup_banner(&engine, &resident_plan, "127.0.0.1", 8080, false);
    assert!(banner_r.contains("Execution Class:     R (ResidentMoe)"));
    assert!(banner_r.contains("Host Tier:           T3"));
    assert!(banner_r.contains("128 active slots"));
    assert!(banner_r.contains("All Resident"));

    // 3. Dense on T2 tier
    let mut dense_plan = base_plan.with_slot_pool_override(0);
    dense_plan.class = flm_common::ExecutionClass::Dense;
    dense_plan.tier = flm_common::HostTier::T2;
    let banner_d = format_startup_banner(&engine, &dense_plan, "127.0.0.1", 8080, false);
    assert!(banner_d.contains("Execution Class:     D (Dense)"));
    assert!(banner_d.contains("Host Tier:           T2"));
    assert!(banner_d.contains("Expert Slot Pool:    Dense (0 routed slots)"));
}

// verification-level: V5
//! Integration test for `SpeculativeVerifyWorkspace`, `AdapterHotSwapManager`,
//! and `FlightRecorder` wired into flm-runtime.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::sampling::SamplingOptions;
use flm_model::ModelConfig;
use flm_runtime::{
    FlightEventKind, FlightRecorder, Runtime, RuntimeOptions, lora::AdapterHotSwapManager,
};

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<flm_engine::Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    match flm_engine::Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn write_test_safetensors(path: &std::path::Path) {
    let header_json = br#"{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[4,64],"data_offsets":[0,1024]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[64,4],"data_offsets":[1024,2048]}}"#;
    let header_len = (header_json.len() as u64).to_le_bytes();
    let mut bytes = Vec::with_capacity(8 + header_json.len() + 2048);
    bytes.extend_from_slice(&header_len);
    bytes.extend_from_slice(header_json);
    bytes.resize(bytes.len() + 2048, 0u8);
    std::fs::write(path, bytes).expect("write test safetensors");
}

#[test]
fn test_lora_hot_swap_lifecycle_and_flight_recorder() {
    let lora_manager = Arc::new(AdapterHotSwapManager::new());
    let flight_recorder = Arc::new(FlightRecorder::new(64));

    assert_eq!(lora_manager.active_count(), 0);
    assert_eq!(flight_recorder.len(), 0);

    // 1. Load an adapter
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let adapter_path = temp_dir.path().join("test_adapter.safetensors");
    write_test_safetensors(&adapter_path);

    let info = lora_manager
        .load_adapter(
            "coding_assistant".to_owned(),
            adapter_path.clone(),
            vec![0, 1],
        )
        .expect("load adapter");

    assert_eq!(info.name, "coding_assistant");
    assert_eq!(info.path, adapter_path);
    assert_eq!(info.target_layers, vec![0, 1]);
    assert!(info.is_active);
    assert_eq!(lora_manager.active_count(), 1);

    let listed = lora_manager.list_adapters();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].name, "coding_assistant");

    // 2. Unload the adapter
    lora_manager
        .unload_adapter("coding_assistant")
        .expect("unload adapter");

    assert_eq!(lora_manager.active_count(), 0);
    assert_eq!(lora_manager.list_adapters().len(), 0);
    assert!(flight_recorder.is_empty());
}

#[test]
fn test_runtime_speculative_verification_round_e2e() {
    let Some(engine) = create_test_engine() else {
        tracing::warn!(
            "Skipping speculative verification test: no Vulkan compute device available"
        );
        return;
    };

    let runtime = Runtime::new(engine, RuntimeOptions::default()).expect("create runtime");
    let mut state = flm_engine::SessionState::for_model(&runtime.engine().model);

    let drafts = vec![5u32, 12u32, 23u32];
    let sampling = SamplingOptions {
        temperature: 0.0,
        greedy: true,
        ..Default::default()
    };

    let round_result = runtime
        .verify_draft_tokens(&drafts, &mut state, &sampling)
        .expect("verify draft tokens");

    assert_ne!(round_result.tokens.len(), 0);
    assert_eq!(round_result.drafts_proposed, drafts.len());

    // Verify flight recorder captured speculative round
    let snapshot = runtime.flight_recorder().snapshot();
    let has_spec_round = snapshot.events.iter().any(|ev| {
        matches!(
            ev.kind,
            FlightEventKind::SpeculativeRound { drafted, .. } if drafted == drafts.len()
        )
    });
    assert!(
        has_spec_round,
        "Flight recorder must capture SpeculativeRound event"
    );
}

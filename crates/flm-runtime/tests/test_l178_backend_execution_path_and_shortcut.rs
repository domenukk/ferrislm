// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L178.B.1`:
//! 1. `LocalBackend::new` and `resolve_engine_execution_path` report honest `ExecutionPath`
//!    variants (`CpuReference`, `WebGpu`, `GpuVulkan`) across `flm_ops::CpuDevice`, `force_cpu`,
//!    `WgpuDevice`, and `Vulkan` (including software rasterizers like Mesa Lavapipe).
//! 2. `DirectReplyShortcut` microsecond timing helpers (`with_timings_us`, `ttft_ms`,
//!    `total_duration_ms`, `decode_tok_s`) and `#[serde(default)]` backward compatibility.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_agent::{ExecutionPath, InferenceBackend as AgentInferenceBackend};
use flm_engine::{Engine, create_cpu_device};
use flm_model::ModelConfig;
use flm_runtime::{
    DirectReplyShortcut, LocalBackend, RuntimeOptions, backend::resolve_engine_execution_path,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{BackendKind, ComputeDevice};

const EDGE0_8B_CONFIG_REL: &str = "../../models/edge0-8b/config.json";
const TEST_HIDDEN_LAYERS: usize = 2;
const TEST_EXPERTS_PER_LAYER: usize = 4;
const TEST_EXPERTS_PER_TOK: usize = 2;
const TEST_VOCAB_SIZE: usize = 512;
const TEST_HIDDEN_SIZE: usize = 128;
const TEST_INTERMEDIATE_SIZE: usize = 256;

const LEGACY_SHORTCUT_JSON: &str =
    r#"{"text":"42 is the answer.","prompt_tokens":18,"completion_tokens":4}"#;
const SAMPLE_TEXT: &str = "Direct reply hello";
const SAMPLE_PROMPT_TOKENS: u32 = 24;
const SAMPLE_COMPLETION_TOKENS: u32 = 20;
const SAMPLE_TTFT_US: u64 = 12_500;
const SAMPLE_DECODE_US: u64 = 40_000;
const SAMPLE_TOTAL_US: u64 = 52_500;
const EXPECTED_TTFT_MS: f32 = 12.5;
const EXPECTED_TOTAL_MS: f32 = 52.5;
const EXPECTED_DECODE_TOK_S: f32 = 500.0;
const SINGLE_CHUNK_TOTAL_US: u64 = 25_000;
const SINGLE_CHUNK_TOKENS: u32 = 5;
const EXPECTED_SINGLE_CHUNK_TOK_S: f32 = 200.0;
const OVERFLOW_COMPLETION_TOKENS: u32 = 100_000;
const ONE_SECOND_US: u64 = 1_000_000;
const FLOAT_EPSILON: f32 = 1e-3;

fn compact_test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let config_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(EDGE0_8B_CONFIG_REL);
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = TEST_HIDDEN_LAYERS;
    config.num_experts = TEST_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TEST_EXPERTS_PER_TOK;
    config.vocab_size = TEST_VOCAB_SIZE;
    config.hidden_size = TEST_HIDDEN_SIZE;
    config.moe_intermediate_size = TEST_INTERMEDIATE_SIZE;
    config.intermediate_size = TEST_INTERMEDIATE_SIZE;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 2;
    config.head_dim = 32;
    Ok(config)
}

#[test]
fn local_backend_reports_honest_execution_path_across_cpu_wgpu_and_vulkan()
-> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let config = compact_test_model_config()?;
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // 1. Native `CpuDevice` (`flm_ops::CpuDevice`) -> `ExecutionPath::CpuReference`.
    let cpu_device = create_cpu_device();
    let mut cpu_engine = Engine::with_dummy(cpu_device, &config, Arc::clone(&tokenizer))?;
    cpu_engine.force_cpu = false;
    assert_eq!(
        resolve_engine_execution_path(&cpu_engine),
        ExecutionPath::CpuReference,
        "CpuDevice must resolve to CpuReference even when force_cpu is false"
    );
    let cpu_backend = LocalBackend::from_engine(Arc::new(cpu_engine), RuntimeOptions::default())?;
    assert_eq!(
        cpu_backend.caps().execution_path,
        ExecutionPath::CpuReference
    );

    // 2. `WgpuDevice` (`BackendKind::Wgpu`) -> `ExecutionPath::WebGpu`, and `force_cpu` -> `CpuReference`.
    let wgpu_device: Arc<dyn ComputeDevice> = Arc::new(gpu_compute::wgpu::WgpuDevice::new()?);
    assert_eq!(wgpu_device.backend_kind(), BackendKind::Wgpu);
    let mut wgpu_forced_cpu =
        Engine::with_dummy(Arc::clone(&wgpu_device), &config, Arc::clone(&tokenizer))?;
    wgpu_forced_cpu.force_cpu = true;
    assert_eq!(
        resolve_engine_execution_path(&wgpu_forced_cpu),
        ExecutionPath::CpuReference,
        "force_cpu on a WgpuDevice engine must override execution_path to CpuReference"
    );

    let wgpu_engine = Engine::with_dummy(wgpu_device, &config, Arc::clone(&tokenizer))?;
    assert!(!wgpu_engine.force_cpu);
    assert_eq!(
        resolve_engine_execution_path(&wgpu_engine),
        ExecutionPath::WebGpu
    );
    let wgpu_backend = LocalBackend::from_engine(Arc::new(wgpu_engine), RuntimeOptions::default())?;
    assert_eq!(wgpu_backend.caps().execution_path, ExecutionPath::WebGpu);

    // 3. `Vulkan` (`gpu_compute::vulkan::Context`, including Mesa Lavapipe) -> `ExecutionPath::GpuVulkan`.
    let vulkan_device: Arc<dyn ComputeDevice> = Arc::new(gpu_compute::vulkan::Context::new()?);
    assert_eq!(vulkan_device.backend_kind(), BackendKind::Vulkan);
    let mut vk_forced_cpu =
        Engine::with_dummy(Arc::clone(&vulkan_device), &config, Arc::clone(&tokenizer))?;
    vk_forced_cpu.force_cpu = true;
    assert_eq!(
        resolve_engine_execution_path(&vk_forced_cpu),
        ExecutionPath::CpuReference,
        "force_cpu on a Vulkan engine must override execution_path to CpuReference"
    );

    let vk_engine = Engine::with_dummy(vulkan_device, &config, tokenizer)?;
    assert!(!vk_engine.force_cpu);
    assert_eq!(
        resolve_engine_execution_path(&vk_engine),
        ExecutionPath::GpuVulkan
    );
    let vk_backend = LocalBackend::from_engine(Arc::new(vk_engine), RuntimeOptions::default())?;
    assert_eq!(vk_backend.caps().execution_path, ExecutionPath::GpuVulkan);

    Ok(())
}

#[test]
fn direct_reply_shortcut_microsecond_timings_and_serde_backcompat()
-> Result<(), Box<dyn std::error::Error>> {
    let default_shortcut = DirectReplyShortcut::default();
    assert_eq!(default_shortcut.ttft_us, 0);
    assert_eq!(default_shortcut.decode_duration_us, 0);
    assert_eq!(default_shortcut.total_duration_us, 0);
    assert!(default_shortcut.ttft_ms().abs() < FLOAT_EPSILON);
    assert!(default_shortcut.total_duration_ms().abs() < FLOAT_EPSILON);
    assert!(default_shortcut.decode_tok_s().abs() < FLOAT_EPSILON);

    // Legacy JSON without timing fields deserializes cleanly with zeroed microsecond defaults.
    let decoded_legacy: DirectReplyShortcut = serde_json::from_str(LEGACY_SHORTCUT_JSON)?;
    assert_eq!(decoded_legacy.text, "42 is the answer.");
    assert_eq!(decoded_legacy.prompt_tokens, 18);
    assert_eq!(decoded_legacy.completion_tokens, 4);
    assert_eq!(decoded_legacy.ttft_us, 0);
    assert_eq!(decoded_legacy.decode_duration_us, 0);
    assert_eq!(decoded_legacy.total_duration_us, 0);
    assert!(decoded_legacy.decode_tok_s().abs() < FLOAT_EPSILON);

    // Multi-chunk timed shortcut computes exact ttft_ms, total_duration_ms, and decode_tok_s.
    let timed = DirectReplyShortcut {
        text: SAMPLE_TEXT.to_owned(),
        prompt_tokens: SAMPLE_PROMPT_TOKENS,
        completion_tokens: SAMPLE_COMPLETION_TOKENS,
        ..DirectReplyShortcut::default()
    }
    .with_timings_us(SAMPLE_TTFT_US, SAMPLE_DECODE_US, SAMPLE_TOTAL_US);
    assert_eq!(timed.ttft_us, SAMPLE_TTFT_US);
    assert_eq!(timed.decode_duration_us, SAMPLE_DECODE_US);
    assert_eq!(timed.total_duration_us, SAMPLE_TOTAL_US);
    assert!((timed.ttft_ms() - EXPECTED_TTFT_MS).abs() < FLOAT_EPSILON);
    assert!((timed.total_duration_ms() - EXPECTED_TOTAL_MS).abs() < FLOAT_EPSILON);
    assert!((timed.decode_tok_s() - EXPECTED_DECODE_TOK_S).abs() < FLOAT_EPSILON);

    // Serde round-trip preserves Eq including microsecond timing fields.
    let encoded = serde_json::to_string(&timed)?;
    let round_tripped: DirectReplyShortcut = serde_json::from_str(&encoded)?;
    assert_eq!(round_tripped, timed);

    // Single-chunk instant decode (`decode_duration_us == 0`) falls back to `total_duration_us`.
    let single_chunk = DirectReplyShortcut {
        text: SAMPLE_TEXT.to_owned(),
        prompt_tokens: SAMPLE_PROMPT_TOKENS,
        completion_tokens: SINGLE_CHUNK_TOKENS,
        ..DirectReplyShortcut::default()
    }
    .with_timings_us(SINGLE_CHUNK_TOTAL_US, 0, SINGLE_CHUNK_TOTAL_US);
    assert!((single_chunk.decode_tok_s() - EXPECTED_SINGLE_CHUNK_TOK_S).abs() < FLOAT_EPSILON);

    // Zero completion tokens always yields 0.0 tok/s even with non-zero durations.
    let zero_tokens = DirectReplyShortcut {
        text: String::new(),
        prompt_tokens: SAMPLE_PROMPT_TOKENS,
        completion_tokens: 0,
        ..DirectReplyShortcut::default()
    }
    .with_timings_us(SAMPLE_TTFT_US, SAMPLE_DECODE_US, SAMPLE_TOTAL_US);
    assert!(zero_tokens.decode_tok_s().abs() < FLOAT_EPSILON);

    // Large completion_tokens above u16::MAX saturates cleanly to u16::MAX without cast overflow.
    let saturated = DirectReplyShortcut {
        text: SAMPLE_TEXT.to_owned(),
        prompt_tokens: SAMPLE_PROMPT_TOKENS,
        completion_tokens: OVERFLOW_COMPLETION_TOKENS,
        ..DirectReplyShortcut::default()
    }
    .with_timings_us(SAMPLE_TTFT_US, ONE_SECOND_US, ONE_SECOND_US);
    assert!((saturated.decode_tok_s() - f32::from(u16::MAX)).abs() < 1.0);

    Ok(())
}

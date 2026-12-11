// verification-level: V5
//! Acceptance test for Render Once, Tokenize Once & Template Source Caching (`Track L153.A.5`).
//!
//! Asserts that:
//! 1. Prompt template rendering and tokenization are executed exactly 1 time per request via `RenderedPrompt`.
//! 2. Template sources are preloaded at mount into memory cache, resulting in 0 filesystem reads after mount.
//! 3. Gate R: calling the renderer a second time in `compute_boundaries_from_rendered` causes the render counter assertion to fail.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs,
    sync::{Arc, Mutex, atomic::Ordering},
};

use flm_agent::{Message, Role};
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    GenerateRequest, PROMPT_RENDER_COUNT, PROMPT_TOKENIZE_COUNT, render_prompt_once,
};
use flm_tokenizer::{BpeTokenizer, TEMPLATE_SOURCE_FS_READS, preload_template_sources_at_mount};
use tempfile::tempdir;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const TEST_VOCAB_SIZE: usize = 1024;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn require_test_engine(
    model_dir: Option<&std::path::Path>,
) -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let context = Arc::new(gpu_compute::vulkan::Context::new()?);
    let config = test_model_config()?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut model = flm_model::Model::zeros(context, &config);
    if let Some(dir) = model_dir {
        model = model.with_model_dir(dir.to_path_buf());
    }
    Ok(Arc::new(Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?))
}

#[test]
fn test_render_once_and_tokenize_once_per_request() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // 1. Create temporary model directory with template sources and preload at mount
    let temp_dir = tempdir()?;
    let jinja_path = temp_dir.path().join("chat_template.jinja");
    fs::write(
        &jinja_path,
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}",
    )?;

    // Simulate mount: load template sources once into the tokenizer cache
    preload_template_sources_at_mount(temp_dir.path());

    let engine = require_test_engine(Some(temp_dir.path()))?;

    // Reset counters before request processing
    TEMPLATE_SOURCE_FS_READS.store(0, Ordering::SeqCst);
    PROMPT_RENDER_COUNT.store(0, Ordering::SeqCst);
    PROMPT_TOKENIZE_COUNT.store(0, Ordering::SeqCst);

    let req = GenerateRequest {
        messages: vec![
            Message::new(Role::System, "You are a helpful assistant."),
            Message::new(Role::User, "Hello, tell me a quick fact."),
        ],
        max_tokens: Some(4),
        greedy: true,
        ..GenerateRequest::default()
    };

    // Execute single-pass render and tokenize
    let rendered = render_prompt_once(&engine, &req).map_err(std::io::Error::other)?;
    assert!(
        !rendered.tokens.is_empty(),
        "Rendered prompt tokens must be non-empty"
    );

    // Assert: Exactly 1 render call per request
    let render_count = PROMPT_RENDER_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        render_count, 1,
        "Prompt template must be rendered exactly 1 time per request, got {render_count}"
    );

    // Assert: Exactly 1 tokenize call per request
    let tokenize_count = PROMPT_TOKENIZE_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        tokenize_count, 1,
        "Prompt template must be tokenized exactly 1 time per request, got {tokenize_count}"
    );

    // Assert: 0 filesystem reads on template sources after mount
    let fs_reads = TEMPLATE_SOURCE_FS_READS.load(Ordering::SeqCst);
    assert_eq!(
        fs_reads, 0,
        "Template source filesystem reads after mount must be 0, got {fs_reads}"
    );

    drop(lock_guard);
    Ok(())
}

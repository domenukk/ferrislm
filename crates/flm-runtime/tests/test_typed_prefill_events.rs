// verification-level: V5
//! The agent-facing stream reports prompt prefill as typed `TokenEvent::Prefill` progress (cache
//! hits included) instead of packing counts into `Queued`, and each request's time-to-first-token
//! breakdown is recorded under its own session.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use flm_agent::{InferenceBackend, SessionId, TokenEvent};
use flm_common::GenerationConfig;
use flm_engine::{DevicePreference, Engine, select_compute_device};
use flm_model::ModelConfig;
use flm_runtime::{LocalBackend, RuntimeOptions, backend::take_ttft_breakdown_for_session};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};

const MODEL_SEED: u64 = 0x7E9E_D9FE_F111;

fn tiny_backend() -> LocalBackend {
    let vocab: HashMap<String, u32> = (0..64_u32).map(|id| (format!("tok{id}"), id)).collect();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_vocab(vocab, Some(2), Some(1)));
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 0,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: tokenizer.vocab_size(),
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string()).expect("valid tiny config");
    let device = select_compute_device(DevicePreference::Cpu).expect("CPU device");
    let model = Arc::new(
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, MODEL_SEED),
    );
    let engine = Arc::new(
        Engine::new(model, tokenizer, GenerationConfig::default())
            .expect("Engine::new")
            .with_force_cpu(true),
    );
    LocalBackend::from_engine(engine, RuntimeOptions::default()).expect("LocalBackend")
}

/// `(cached, processed, total)` of every `Prefill` event of one request, and whether any
/// `Queued` event still carried packed prefill counts.
async fn prefill_events(
    backend: &LocalBackend,
    session: &str,
    prompt: Vec<u32>,
) -> (Vec<(u32, u32, u32)>, bool) {
    let request = flm_agent::GenerateRequest {
        partial_token_ids: Some(prompt),
        temperature: 0.0,
        max_tokens: Some(flm_agent::TokenCount::new(2)),
        session_id: Some(SessionId::new(session)),
        ..flm_agent::GenerateRequest::default()
    };
    let mut handle = backend.generate(request).await.expect("generate");
    let mut prefill = Vec::new();
    let mut packed_queue_counts = false;
    while let Some(event) = handle.next_event().await {
        match event {
            TokenEvent::Prefill {
                cached_tokens,
                processed_tokens,
                total_tokens,
            } => prefill.push((cached_tokens, processed_tokens, total_tokens)),
            TokenEvent::Queued {
                queue_position: 0,
                estimated_wait_ms: Some(value),
            } if value > u64::from(u32::MAX) => packed_queue_counts = true,
            TokenEvent::Finish | TokenEvent::Error(_) => break,
            TokenEvent::Queued { .. } | TokenEvent::Content(_) | TokenEvent::Reasoning(_) => {}
        }
    }
    (prefill, packed_queue_counts)
}

#[tokio::test]
async fn prefill_progress_is_typed_and_reports_prefix_cache_hits() {
    let backend = tiny_backend();
    let first_prompt: Vec<u32> = (3..40).collect();

    let (first, packed) = prefill_events(&backend, "typed-prefill", first_prompt.clone()).await;
    assert!(
        !packed,
        "prefill counts are never packed into Queued events"
    );
    let (_, last_processed, last_total) = *first.last().expect("prefill progress is reported");
    assert_eq!(last_total, u32::try_from(first_prompt.len()).expect("u32"));
    assert_eq!(
        last_processed, last_total,
        "prefill ends with every token processed"
    );
    for &(cached, processed, total) in &first {
        assert!(cached <= total && processed <= total, "{first:?}");
    }

    let mut extended_prompt = first_prompt;
    extended_prompt.extend(40..48);
    let (second, packed) = prefill_events(&backend, "typed-prefill", extended_prompt).await;
    assert!(!packed);
    let (cached, processed, total) = *second.first().expect("prefill progress is reported");
    assert!(
        cached > 0 && cached <= processed && processed <= total,
        "an extended prompt in the same session restores the cached prefix: {second:?}"
    );
}

#[tokio::test]
async fn each_session_takes_the_breakdown_of_its_own_request() {
    let backend = tiny_backend();
    let short_prompt: Vec<u32> = (3..12).collect();
    let long_prompt: Vec<u32> = (3..30).collect();

    drop(prefill_events(&backend, "ttft-session-short", short_prompt.clone()).await);
    drop(prefill_events(&backend, "ttft-session-long", long_prompt.clone()).await);

    let long = take_ttft_breakdown_for_session("ttft-session-long").expect("long breakdown");
    let short = take_ttft_breakdown_for_session("ttft-session-short").expect("short breakdown");
    assert_eq!(
        long.prompt_tokens,
        u32::try_from(long_prompt.len()).expect("u32")
    );
    assert_eq!(
        short.prompt_tokens,
        u32::try_from(short_prompt.len()).expect("u32")
    );
}

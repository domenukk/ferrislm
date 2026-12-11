// verification-level: V5
//! Acceptance tests for L67.2.5: `YieldBudget` (8 ms) and an observable `Abort` bound.
//!
//! Acceptance: `wasm_test_abort_takes_effect_within_one_yield_budget` asserts cancellation
//! lands within one budget; a long prefill still delivers progress messages.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_dedicated_worker);

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};
use flm_common::GenerationConfig;
use flm_engine::Engine;
use flm_model::{Model, ModelConfig};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use flm_web::{WebLocalBackend, WorkerHost, WorkerRequest, WorkerResponse};
use gpu_compute::{
    ComputeDevice,
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};

const FINISH_REASON_ABORT: &str = "abort";
const TEST_INPUT_SEQUENCE_LONG: &str = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen";
const MOCK_TEST_VOCAB_SIZE: usize = 2048;

fn build_test_model_and_engine(device: &Arc<WgpuDevice>) -> (Arc<Engine>, Arc<BpeTokenizer>) {
    let spec = TinyModelSpec {
        num_experts: 0,
        vocab_size: MOCK_TEST_VOCAB_SIZE,
        ..TinyModelSpec::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config must parse");
    let dev_clone = Arc::clone(device);
    let comp_dev: Arc<dyn ComputeDevice> = dev_clone;
    let model = Arc::new(Model::zeros(comp_dev, &config));
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let tok_clone = Arc::clone(&tokenizer);
    let tok_trait: Arc<dyn flm_tokenizer::Tokenizer> = tok_clone;
    let engine = Arc::new(
        Engine::new(model, tok_trait, GenerationConfig::default())
            .expect("engine construction must succeed"),
    );
    (engine, tokenizer)
}

fn create_test_request(id: u64, text: &str, max_tokens: u32) -> WorkerRequest {
    WorkerRequest::Generate {
        request_id: id,
        messages: vec![Message {
            id: MessageId::new("msg-1"),
            role: Role::User,
            content: vec![ContentPart::Text(text.to_owned())],
            meta: MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        max_tokens: Some(max_tokens),
        seed: None,
        session_id: None,
        enable_thinking: None,
        reasoning_budget: None,
        client_handles_tool_calls: false,
    }
}

fn run_abort_takes_effect_within_one_yield_budget() -> futures::future::LocalBoxFuture<'static, ()>
{
    Box::pin(async move {
        let device = match WgpuDevice::new_async(WgpuDeviceOptions::default()).await {
            Ok(dev) => Arc::new(dev),
            Err(err) => {
                tracing::warn!(
                    "Skipping wasm_test_abort_takes_effect_within_one_yield_budget: WebGPU device unavailable: {err}"
                );
                return;
            }
        };

        let (engine, tokenizer) = build_test_model_and_engine(&device);
        let backend = WebLocalBackend::with_engine_and_tokenizer(
            Arc::clone(&device),
            Arc::clone(&engine),
            Arc::clone(&tokenizer),
        );
        let mut host = WorkerHost::with_backend(backend);

        // Part 1: Verify cooperative cancellation lands within one budget (<= 8 ms / 1 decode step)
        let request_id = 42u64;
        let req = create_test_request(request_id, "hello world test abort", 32);

        let mut responses: Vec<WorkerResponse> = Vec::new();
        let mut token_count_after_abort = 0usize;
        let abort_triggered = Arc::new(AtomicBool::new(false));

        let abort_flag_clone = Arc::clone(&abort_triggered);
        let host_for_abort = host.clone();

        // Spawn abort after first token
        let res = host
            .handle_request_with_progress(
                req,
                |resp| {
                    if let WorkerResponse::TokenChunk { .. } = &resp {
                        if abort_flag_clone.load(Ordering::SeqCst) {
                            token_count_after_abort += 1;
                        } else {
                            abort_flag_clone.store(true, Ordering::SeqCst);
                            host_for_abort.queue_request(WorkerRequest::Abort { request_id });
                        }
                    }
                    responses.push(resp);
                },
                |_, _| true,
            )
            .await;

        assert!(res.is_ok(), "Generation with abort should exit Ok");
        assert!(
            token_count_after_abort <= 1,
            "Cancellation must land within one yield budget step: generated {token_count_after_abort} tokens after abort signal"
        );

        let finish_reason = responses
            .iter()
            .find_map(|r| match r {
                WorkerResponse::Finish {
                    request_id: 42,
                    reason,
                    ..
                } => Some(reason.as_str()),
                _ => None,
            })
            .expect("Must emit Finish response");
        assert_eq!(
            finish_reason, FINISH_REASON_ABORT,
            "Finish reason must be '{FINISH_REASON_ABORT}', got '{finish_reason}'"
        );

        // Part 2: Long prefill still delivers progress messages
        let prefill_req_id = 99u64;
        let long_req = create_test_request(prefill_req_id, TEST_INPUT_SEQUENCE_LONG, 4);
        let mut progress_events: Vec<(usize, usize)> = Vec::new();
        let mut long_responses: Vec<WorkerResponse> = Vec::new();

        let prefill_result = host
            .handle_request_with_progress(
                long_req,
                |resp| long_responses.push(resp),
                |processed, total| {
                    progress_events.push((processed, total));
                    true
                },
            )
            .await;

        assert!(
            prefill_result.is_ok(),
            "Long prefill generation must succeed"
        );
        assert!(
            !long_responses.is_empty(),
            "Long prefill generation must emit worker responses"
        );
        assert!(
            !progress_events.is_empty(),
            "A long prefill must deliver progress messages (got 0 progress events)"
        );
        assert!(
            progress_events.len() >= 2,
            "A long prefill must deliver multiple progress messages (got {})",
            progress_events.len()
        );

        let (first_proc, first_total) = progress_events[0];
        let (last_proc, last_total) = *progress_events.last().expect("last progress event");
        assert_eq!(
            first_total, last_total,
            "Total prompt tokens must match across progress events"
        );
        assert!(
            first_proc < last_proc,
            "Progress must be monotonically increasing"
        );
        assert_eq!(
            last_proc, last_total,
            "Final progress must reach total tokens"
        );
    })
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test(async)]
fn wasm_test_abort_takes_effect_within_one_yield_budget()
-> futures::future::LocalBoxFuture<'static, ()> {
    run_abort_takes_effect_within_one_yield_budget()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn wasm_test_abort_takes_effect_within_one_yield_budget() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, run_abort_takes_effect_within_one_yield_budget());
}

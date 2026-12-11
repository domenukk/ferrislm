//! Shared router, tokenizer, and five-surface request harness for `test_l140_sampler_fields_reach_chain`.

use std::sync::Arc;

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_common::sampling::SamplingParams;
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig, names, router::build_router,
};
use flm_testkit::tiny_model::TinyModelSpec;
use serde_json::{Value, json};
use tower::ServiceExt;

pub(crate) const TEST_MODEL: &str = "flm-l140-sampler-model";
pub(crate) const TEST_PROMPT: &str = "verify sampler pipeline parity";
pub(crate) const TEST_MAX_TOKENS: usize = 6;
pub(crate) const TEST_SEED: u64 = 42;
const MAX_BODY_READ_BYTES: usize = 1_048_576;

#[derive(Debug)]
struct SamplerParityTestTokenizer {
    inner: Arc<dyn flm_tokenizer::Tokenizer>,
    prompt_tokens: Vec<u32>,
}

impl flm_tokenizer::Tokenizer for SamplerParityTestTokenizer {
    fn encode_into(
        &self,
        text: &str,
        _options: flm_tokenizer::EncodeOptions,
        _scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        if text == "\n" {
            out.extend_from_slice(&[16, 17, 18, 19]);
        } else {
            out.extend_from_slice(&self.prompt_tokens);
        }
        Ok(())
    }

    fn decode_into(
        &self,
        ids: &[u32],
        options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        self.inner.decode_into(ids, options, out)
    }

    fn vocab_size(&self) -> usize {
        512
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn eos_token_ids(&self) -> &[u32] {
        self.inner.eos_token_ids()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }
}

fn resolve_repeating_prompt_tokens(runtime: &flm_runtime::Runtime) -> Vec<u32> {
    let engine = runtime.engine();
    let mut candidate_tok = 202_u32;
    for _ in 0..4 {
        let trial = vec![14, 15, 16, 17, candidate_tok, 18, 14, 15, 16, 17];
        let mut session = engine.create_session().expect("create trial session");
        session.set_cpu_logits_required(true);
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        engine
            .prefill(
                &trial,
                &mut session,
                Some(engine.prefill_chunk_size),
                &mut logits,
            )
            .expect("trial prefill");
        let mut ws = flm_engine::SamplingWorkspace::new(512);
        let params = flm_engine::SamplingParams::from_core_params(&SamplingParams::greedy());
        let out = ws
            .sample_token_with_output(&mut logits, &trial, &params)
            .expect("sample trial step 0");
        if out.token_id.get() == candidate_tok {
            return trial;
        }
        candidate_tok = out.token_id.get();
    }
    vec![14, 15, 16, 17, candidate_tok, 18, 14, 15, 16, 17]
}

pub(crate) fn build_test_app() -> (Router, Arc<RuntimeBackend>) {
    let options = flm_runtime::RuntimeOptions::default();
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 512,
    };
    let config_json = spec.config_json_string();
    let backend = if let Some(runtime) =
        flm_runtime::Runtime::with_dummy_engine(&config_json, options.clone())
    {
        let prompt_tokens = resolve_repeating_prompt_tokens(&runtime);
        let tok: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(SamplerParityTestTokenizer {
            inner: Arc::clone(&runtime.engine().tokenizer),
            prompt_tokens,
        });
        Arc::new(
            RuntimeBackend::new_with_model(runtime, TEST_MODEL)
                .with_tokenizer(tok)
                .with_direct_sampler_chain(true),
        )
    } else {
        Arc::new(RuntimeBackend::with_options(TEST_MODEL, options).with_direct_sampler_chain(true))
    };
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()));
    (build_router(state), backend)
}

pub(crate) async fn post_json(router: &Router, path: &str, payload: Value) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header(names::HEADER_CONTENT_TYPE, names::MIME_APPLICATION_JSON)
        .body(Body::from(payload.to_string()))
        .expect("request builder must succeed");
    let resp = router
        .clone()
        .oneshot(req)
        .await
        .expect("oneshot request must succeed");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), MAX_BODY_READ_BYTES)
        .await
        .expect("body collection must succeed");
    let text = String::from_utf8(bytes.to_vec()).expect("response must be valid UTF-8");
    (status, text)
}

pub(crate) fn merge_json_objects(mut base: Value, extra: &Value) -> Value {
    if let (Some(base_obj), Some(extra_obj)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in extra_obj {
            base_obj.insert(k.clone(), v.clone());
        }
    }
    base
}

fn sampled_tokens_from_backend(backend: &RuntimeBackend) -> Vec<u32> {
    backend
        .last_sample_outputs()
        .into_iter()
        .map(|o| o.token_id.get())
        .collect()
}

pub(crate) async fn call_all_five_non_stream_surfaces(
    router: &Router,
    backend: &RuntimeBackend,
    extra_fields: &Value,
    expected_params: &SamplingParams,
    expected_text: &str,
    expected_tokens: &[u32],
    case_label: &str,
) {
    let common_defaults = json!({
        "top_k": 20,
        "top_p": 0.95,
    });
    let merged_fields = merge_json_objects(common_defaults, extra_fields);

    // 1. POST /completion (llama.cpp)
    let llama_payload = merge_json_objects(
        json!({
            "prompt": TEST_PROMPT,
            "n_predict": TEST_MAX_TOKENS,
            "stream": false,
        }),
        &merged_fields,
    );
    let (status, body) = post_json(router, names::PATH_COMPLETION, llama_payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "[{case_label}] /completion failed: {body}"
    );
    let parsed: Value = serde_json::from_str(&body).expect("valid JSON from /completion");
    assert_eq!(
        parsed["content"].as_str().unwrap_or("").trim_end(),
        expected_text.trim_end(),
        "[{case_label}] /completion content mismatch"
    );
    assert_eq!(
        sampled_tokens_from_backend(backend),
        expected_tokens,
        "[{case_label}] /completion token IDs mismatch"
    );
    assert_eq!(
        backend
            .last_sampling_params()
            .as_ref()
            .expect("recorded sampling params"),
        expected_params,
        "[{case_label}] /completion recorded SamplingParams mismatch"
    );

    // 2. POST /v1/completions (OpenAI completions)
    let oai_comp_payload = merge_json_objects(
        json!({
            "model": TEST_MODEL,
            "prompt": TEST_PROMPT,
            "max_tokens": TEST_MAX_TOKENS,
            "stream": false,
        }),
        &merged_fields,
    );
    let (status, body) = post_json(router, names::PATH_V1_COMPLETIONS, oai_comp_payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "[{case_label}] /v1/completions failed: {body}"
    );
    let parsed: Value = serde_json::from_str(&body).expect("valid JSON from /v1/completions");
    assert_eq!(
        parsed["choices"][0]["text"]
            .as_str()
            .unwrap_or("")
            .trim_end(),
        expected_text.trim_end(),
        "[{case_label}] /v1/completions text mismatch"
    );
    assert_eq!(
        sampled_tokens_from_backend(backend),
        expected_tokens,
        "[{case_label}] /v1/completions token IDs mismatch"
    );
    assert_eq!(
        backend
            .last_sampling_params()
            .as_ref()
            .expect("recorded sampling params"),
        expected_params,
        "[{case_label}] /v1/completions recorded SamplingParams mismatch"
    );

    // 3. POST /v1/chat/completions (OpenAI chat completions)
    let oai_chat_payload = merge_json_objects(
        json!({
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": TEST_PROMPT}],
            "max_tokens": TEST_MAX_TOKENS,
            "stream": false,
        }),
        &merged_fields,
    );
    let (status, body) = post_json(router, names::PATH_V1_CHAT_COMPLETIONS, oai_chat_payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "[{case_label}] /v1/chat/completions failed: {body}"
    );
    let parsed: Value = serde_json::from_str(&body).expect("valid JSON from /v1/chat/completions");
    assert_eq!(
        parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim_end(),
        expected_text.trim_end(),
        "[{case_label}] /v1/chat/completions content mismatch"
    );
    assert_eq!(
        sampled_tokens_from_backend(backend),
        expected_tokens,
        "[{case_label}] /v1/chat/completions token IDs mismatch"
    );
    assert_eq!(
        backend
            .last_sampling_params()
            .as_ref()
            .expect("recorded sampling params"),
        expected_params,
        "[{case_label}] /v1/chat/completions recorded SamplingParams mismatch"
    );

    // 4. POST /api/generate (Ollama generate)
    let ollama_options = merge_json_objects(
        json!({
            "num_predict": TEST_MAX_TOKENS,
        }),
        &merged_fields,
    );
    let ollama_gen_payload = json!({
        "model": TEST_MODEL,
        "prompt": TEST_PROMPT,
        "stream": false,
        "options": ollama_options,
    });
    let (status, body) = post_json(router, names::PATH_API_GENERATE, ollama_gen_payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "[{case_label}] /api/generate failed: {body}"
    );
    let parsed: Value = serde_json::from_str(&body).expect("valid JSON from /api/generate");
    assert_eq!(
        parsed["response"].as_str().unwrap_or("").trim_end(),
        expected_text.trim_end(),
        "[{case_label}] /api/generate response mismatch"
    );
    assert_eq!(
        sampled_tokens_from_backend(backend),
        expected_tokens,
        "[{case_label}] /api/generate token IDs mismatch"
    );
    assert_eq!(
        backend
            .last_sampling_params()
            .as_ref()
            .expect("recorded sampling params"),
        expected_params,
        "[{case_label}] /api/generate recorded SamplingParams mismatch"
    );

    // 5. POST /api/chat (Ollama chat)
    let ollama_chat_payload = json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "stream": false,
        "options": ollama_options,
    });
    let (status, body) = post_json(router, names::PATH_API_CHAT, ollama_chat_payload).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "[{case_label}] /api/chat failed: {body}"
    );
    let parsed: Value = serde_json::from_str(&body).expect("valid JSON from /api/chat");
    assert_eq!(
        parsed["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim_end(),
        expected_text.trim_end(),
        "[{case_label}] /api/chat content mismatch"
    );
    assert_eq!(
        sampled_tokens_from_backend(backend),
        expected_tokens,
        "[{case_label}] /api/chat token IDs mismatch"
    );
    assert_eq!(
        backend
            .last_sampling_params()
            .as_ref()
            .expect("recorded sampling params"),
        expected_params,
        "[{case_label}] /api/chat recorded SamplingParams mismatch"
    );
}

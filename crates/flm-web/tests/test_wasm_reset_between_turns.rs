// verification-level: V5
//! Browser WebAssembly integration test: real `flm-tiny-english` greedy inference on WebGPU stays
//! bit-identical across session resets in between turns.
//!
//! `WebLocalBackend` caches at most `MAX_CACHED_WEB_SESSIONS` (4) warm sessions; once the cache is
//! full every further turn evicts the oldest session and calls `SessionState::reset()` on it before
//! reuse. Running more than four turns with alternating prompts therefore exercises reset reuse,
//! and a mid-run `WorkerRequest::Initialize` exercises a full engine reload in between.
#![cfg(test)]
#![cfg(target_arch = "wasm32")]

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};
use flm_web::{WebLocalBackend, WorkerHost, WorkerRequest, WorkerResponse};
use futures::future::LocalBoxFuture;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_dedicated_worker);

const TEST_BASE_URL: &str = match option_env!("FLM_TEST_BASE_URL").as_ref() {
    Some(&url) => url,
    None => "http://127.0.0.1:8765",
};
const ENGLISH_REPO_ID: &str = "test-org/flm-tiny-english";
const MAX_CONTEXT_LENGTH: usize = 1024;
const MAX_TOKENS: u32 = 16;
/// More turns than `MAX_CACHED_WEB_SESSIONS` (4) so evicted sessions are reset and reused.
const TURNS_PER_PHASE: usize = 6;
const FRANCE_PROMPT: &str = "What is the capital of France? Answer in one short sentence.";
const OTHER_PROMPT: &str = "Name a color.";
const EXPECTED_FRANCE_SUBSTRING: &str = "Paris";
const MAX_CACHED_WEB_SESSIONS: usize = 4;

fn user_message(id: &str, text: &str) -> Message {
    Message {
        id: MessageId::new(id),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }
}

fn initialize(host: &mut WorkerHost) -> LocalBoxFuture<'_, ()> {
    Box::pin(async move {
        let mut init_resps = Vec::new();
        host.handle_request(
            WorkerRequest::Initialize {
                model_name: ENGLISH_REPO_ID.to_owned(),
                max_context_length: Some(MAX_CONTEXT_LENGTH),
            },
            |resp| init_resps.push(resp),
        )
        .await
        .expect("Initialize test-org/flm-tiny-english must succeed");
        assert_eq!(
            init_resps,
            vec![WorkerResponse::InitResult {
                success: true,
                error: None,
            }],
            "Initialize must report success"
        );
    })
}

fn generate<'a>(
    host: &'a mut WorkerHost,
    request_id: u64,
    prompt: &'a str,
) -> LocalBoxFuture<'a, String> {
    Box::pin(async move {
        let mut gen_resps = Vec::new();
        host.handle_request(
            WorkerRequest::Generate {
                request_id,
                messages: vec![user_message(&format!("msg-{request_id}"), prompt)],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                max_tokens: Some(MAX_TOKENS),
                seed: None,
                session_id: None,
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            |resp| gen_resps.push(resp),
        )
        .await
        .unwrap_or_else(|err| panic!("Generate request {request_id} must succeed: {err:?}"));
        if let Some(err) = gen_resps.iter().find_map(|r| match r {
            WorkerResponse::Error { error, .. } => Some(error.clone()),
            _ => None,
        }) {
            panic!("Generate request {request_id} emitted an error response: {err}");
        }
        gen_resps
            .iter()
            .filter_map(|r| match r {
                WorkerResponse::TokenChunk {
                    text,
                    is_reasoning: false,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>()
            .trim()
            .to_owned()
    })
}

/// Runs `TURNS_PER_PHASE` alternating turns and returns the reference answer to `OTHER_PROMPT`.
fn run_phase<'a>(
    host: &'a mut WorkerHost,
    first_request_id: u64,
    phase: &'a str,
) -> LocalBoxFuture<'a, String> {
    Box::pin(async move {
        let mut other_reference: Option<String> = None;
        for turn in 0..TURNS_PER_PHASE {
            let request_id = first_request_id + turn as u64;
            let prompt = if turn % 2 == 0 {
                FRANCE_PROMPT
            } else {
                OTHER_PROMPT
            };
            let output = generate(host, request_id, prompt).await;
            if prompt == FRANCE_PROMPT {
                assert!(
                    output.contains(EXPECTED_FRANCE_SUBSTRING),
                    "{phase} turn {turn}: greedy France answer must contain {EXPECTED_FRANCE_SUBSTRING:?}, got {output:?}"
                );
            } else if let Some(reference) = &other_reference {
                assert_eq!(
                    &output, reference,
                    "{phase} turn {turn}: greedy output for {OTHER_PROMPT:?} must stay bit-identical across session resets"
                );
            } else {
                assert!(
                    !output.is_empty(),
                    "{phase} turn {turn}: {OTHER_PROMPT:?} must produce non-empty output"
                );
                other_reference = Some(output);
            }
            let cached = host
                .backend()
                .map_or(0, WebLocalBackend::cached_sessions_count);
            assert!(
                cached <= MAX_CACHED_WEB_SESSIONS,
                "{phase} turn {turn}: warm session cache must stay bounded, got {cached}"
            );
        }
        other_reference.unwrap_or_else(|| panic!("{phase}: no {OTHER_PROMPT:?} turn was executed"))
    })
}

#[wasm_bindgen_test(async)]
fn wasm_test_inference_bit_identical_across_session_resets() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let mut host = WorkerHost::new();
        let mut dl_resps = Vec::new();
        host.handle_request(
            WorkerRequest::DownloadHfModel {
                request_id: 401,
                repo_id: ENGLISH_REPO_ID.to_owned(),
                revision: Some("main".to_owned()),
                hf_token: None,
                base_url: Some(TEST_BASE_URL.to_owned()),
            },
            |resp| dl_resps.push(resp),
        )
        .await
        .expect("DownloadHfModel test-org/flm-tiny-english must succeed");
        assert!(
            !dl_resps.is_empty(),
            "DownloadHfModel must emit at least one worker response"
        );

        initialize(&mut host).await;
        let first_other = run_phase(&mut host, 410, "phase 1 (session reset reuse)").await;

        // Full engine reload in between: outputs must match the pre-reload reference exactly.
        initialize(&mut host).await;
        let second_other = run_phase(&mut host, 430, "phase 2 (after re-Initialize)").await;
        assert_eq!(
            first_other, second_other,
            "greedy output for {OTHER_PROMPT:?} must be identical before and after engine re-initialization"
        );
    })
}

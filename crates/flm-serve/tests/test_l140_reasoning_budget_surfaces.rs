// verification-level: V6
//! Acceptance test for `L140.C.3`: Reasoning budget on every API surface.
//!
//! Verifies:
//! (1) On each surface (`OpenAI`, llama.cpp, Anthropic, Ollama), an 8-token budget on a thinking
//!     fixture forces the close marker within 8 tokens plus the UTF-8 continuation limit.
//! (2) The same request without a budget thinks longer (e.g. 20 tokens).
//! (3) Models without a thinking channel return HTTP `400 Bad Request` naming the issue.
//! (4) Gate R: When the budget is never attached to the thinking DFA, the close marker is never
//!     forced within 8 tokens.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_common::{GenerationConfig, TokenId};
use flm_engine::constrained::{MAX_UTF8_CONTINUATION_TOKENS, ThinkingDfa};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
    names,
    router::build_router,
};
use serde_json::{Value, json};
use tower::ServiceExt;

const THINKING_MODEL: &str = "fixture-thinking-model";
const NON_THINKING_MODEL: &str = "fixture-non-thinking-model";
const MAX_READ_BYTES: usize = 1_048_576;

const TOKEN_PAD: u32 = 0;
const TOKEN_THINK_OPEN: u32 = 1;
const TOKEN_PONDER: u32 = 2;
const TOKEN_THINK_CLOSE: u32 = 3;
const TOKEN_ANSWER: u32 = 4;
const TOKEN_UTF8_LEAD: u32 = 5;
const TOKEN_UTF8_CONT: u32 = 6;
const TOKEN_EOS: u32 = 7;

const UNCONSTRAINED_THINKING_STEPS: usize = 20;

#[derive(Debug, Clone)]
struct TurnExecutionStats {
    thinking_tokens_emitted: usize,
    close_forced_at_step: Option<usize>,
}

#[derive(Debug)]
struct ThinkingFixtureBackend {
    model_name: String,
    supports_reasoning: bool,
    split_utf8_on_step: Option<usize>,
    last_stats: Arc<Mutex<Option<TurnExecutionStats>>>,
    gate_r_detach_budget: AtomicBool,
}

impl ThinkingFixtureBackend {
    fn new_thinking(name: &str) -> (Self, Arc<Mutex<Option<TurnExecutionStats>>>) {
        let stats = Arc::new(Mutex::new(None));
        let backend = Self {
            model_name: name.to_owned(),
            supports_reasoning: true,
            split_utf8_on_step: None,
            last_stats: Arc::clone(&stats),
            gate_r_detach_budget: AtomicBool::new(false),
        };
        (backend, stats)
    }

    fn new_thinking_with_utf8_split(
        name: &str,
        split_step: usize,
    ) -> (Self, Arc<Mutex<Option<TurnExecutionStats>>>) {
        let stats = Arc::new(Mutex::new(None));
        let backend = Self {
            model_name: name.to_owned(),
            supports_reasoning: true,
            split_utf8_on_step: Some(split_step),
            last_stats: Arc::clone(&stats),
            gate_r_detach_budget: AtomicBool::new(false),
        };
        (backend, stats)
    }

    fn new_non_thinking(name: &str) -> Self {
        Self {
            model_name: name.to_owned(),
            supports_reasoning: false,
            split_utf8_on_step: None,
            last_stats: Arc::new(Mutex::new(None)),
            gate_r_detach_budget: AtomicBool::new(false),
        }
    }

    fn set_gate_r_detach_budget(&self, detach: bool) {
        self.gate_r_detach_budget.store(detach, Ordering::SeqCst);
    }
}

impl InferenceBackend for ThinkingFixtureBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn supports_reasoning(&self) -> bool {
        self.supports_reasoning
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        "fixture_adapter".to_owned()
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        if prompt.trim() == "</think>" {
            return Ok(vec![TOKEN_THINK_CLOSE]);
        }
        if prompt.trim() == "<think>" {
            return Ok(vec![TOKEN_THINK_OPEN]);
        }
        let words = prompt.split_whitespace().count().max(1);
        let mut ids = Vec::with_capacity(words);
        for idx in 0..words {
            match u32::try_from(idx + 10) {
                Ok(id) => ids.push(id),
                Err(err) => return Err(err.to_string()),
            }
        }
        Ok(ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let mut out = String::new();
        for &tok in tokens {
            match tok {
                TOKEN_PAD => out.push_str("<pad>"),
                TOKEN_THINK_OPEN => out.push_str("<think>"),
                TOKEN_PONDER => out.push_str("ponder "),
                TOKEN_THINK_CLOSE => out.push_str("</think>"),
                TOKEN_ANSWER => out.push_str("answer "),
                TOKEN_UTF8_LEAD => out.push('\u{00E9}'),
                TOKEN_UTF8_CONT => {}
                TOKEN_EOS => out.push_str("<eos>"),
                other => {
                    if let Err(err) = write!(out, "tok_{other} ") {
                        return Err(err.to_string());
                    }
                }
            }
        }
        Ok(out)
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut thinking_tokens_emitted = 0usize;
        let mut total_tokens_emitted = 0usize;
        let mut close_forced_at_step = None;
        let mut full_output = String::new();

        // 1. Emit opening <think>
        if !callback("<think>", TOKEN_THINK_OPEN)? {
            return Ok(full_output);
        }
        full_output.push_str("<think>");
        total_tokens_emitted = total_tokens_emitted.saturating_add(1);

        // 2. Retrieve active ThinkingDfa installed by flm-serve
        let mut maybe_dfa = if self.gate_r_detach_budget.load(Ordering::SeqCst) {
            // Gate R: Construct ThinkingDfa WITHOUT the reasoning budget attached
            Some(ThinkingDfa::new(flm_engine::CompiledSchema::any()))
        } else {
            flm_serve::api::reasoning_budget::take_active_thinking_dfa()
        };

        if let Some(ref mut dfa) = maybe_dfa {
            let res = dfa.feed_token_bytes(TokenId::new(TOKEN_THINK_OPEN), b"<think>");
            if let Err(err) = res {
                return Err(err.to_string());
            }
        }

        let mut in_thinking = true;
        let mut steps = 0usize;

        while steps < 40 {
            steps = steps.saturating_add(1);

            let mut logits = vec![-50.0_f32; 10];
            if in_thinking {
                if thinking_tokens_emitted >= UNCONSTRAINED_THINKING_STEPS {
                    logits[TOKEN_THINK_CLOSE as usize] = 20.0;
                } else if self.split_utf8_on_step == Some(thinking_tokens_emitted) {
                    logits[TOKEN_UTF8_LEAD as usize] = 25.0;
                } else {
                    logits[TOKEN_PONDER as usize] = 15.0;
                }
            } else {
                logits[TOKEN_ANSWER as usize] = 15.0;
            }

            // Apply reasoning budget from ThinkingDfa if attached
            if let Some(ref dfa) = maybe_dfa {
                dfa.apply_reasoning_budget_to_logits(&mut logits);
            }

            // Greedy argmax selection
            let mut sampled_id = 0u32;
            let mut max_val = f32::NEG_INFINITY;
            for (idx, &slot) in logits.iter().enumerate() {
                if slot > max_val {
                    max_val = slot;
                    match u32::try_from(idx) {
                        Ok(id) => sampled_id = id,
                        Err(err) => return Err(err.to_string()),
                    }
                }
            }

            let (piece, bytes) = match sampled_id {
                TOKEN_THINK_CLOSE => ("</think>", b"</think>".as_slice()),
                TOKEN_PONDER => ("ponder ", b"ponder ".as_slice()),
                TOKEN_UTF8_LEAD => ("\u{00E9}", "é".as_bytes()),
                TOKEN_ANSWER => ("answer ", b"answer ".as_slice()),
                TOKEN_EOS => ("<eos>", b"<eos>".as_slice()),
                _ => ("tok ", b"tok ".as_slice()),
            };

            if let Some(ref mut dfa) = maybe_dfa {
                let res = dfa.feed_token_bytes(TokenId::new(sampled_id), bytes);
                if let Err(err) = res {
                    return Err(err.to_string());
                }
            }

            total_tokens_emitted = total_tokens_emitted.saturating_add(1);
            full_output.push_str(piece);

            if in_thinking {
                if sampled_id == TOKEN_THINK_CLOSE {
                    in_thinking = false;
                    close_forced_at_step = Some(thinking_tokens_emitted);
                } else {
                    thinking_tokens_emitted = thinking_tokens_emitted.saturating_add(1);
                }
            }

            let cont = callback(piece, sampled_id)?;
            if !cont || (!in_thinking && steps >= thinking_tokens_emitted + 2) {
                break;
            }
        }

        let mut guard = match self.last_stats.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = Some(TurnExecutionStats {
            thinking_tokens_emitted,
            close_forced_at_step,
        });
        drop(guard);

        Ok(full_output)
    }
}

async fn post_json(router: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = match Request::builder()
        .method("POST")
        .uri(path)
        .header(names::HEADER_CONTENT_TYPE, names::MIME_APPLICATION_JSON)
        .body(Body::from(body.to_string()))
    {
        Ok(r) => r,
        Err(err) => panic!("request builder must succeed: {err}"),
    };
    let resp = match router.clone().oneshot(req).await {
        Ok(r) => r,
        Err(err) => panic!("oneshot request must succeed: {err}"),
    };
    let status = resp.status();
    let bytes = match to_bytes(resp.into_body(), MAX_READ_BYTES).await {
        Ok(b) => b,
        Err(err) => panic!("body collection must succeed: {err}"),
    };
    let json_val = match serde_json::from_slice::<Value>(&bytes) {
        Ok(val) => val,
        Err(err) => {
            let body_str = String::from_utf8_lossy(&bytes);
            panic!("response must be valid JSON: {err}; body={body_str}");
        }
    };
    (status, json_val)
}

fn build_test_router(backend: Arc<ThinkingFixtureBackend>) -> Router {
    let backend_dyn: Arc<dyn InferenceBackend> = backend;
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()));
    build_router(state)
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. OpenAI Surface (`POST /v1/chat/completions`)
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_openai_reasoning_budget_forces_close_within_limit() {
    let (backend, stats_store) = ThinkingFixtureBackend::new_thinking(THINKING_MODEL);
    let router = build_test_router(Arc::new(backend));

    // A: 8-token budget via `reasoning_budget_tokens: 8`
    let payload_budget = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "analyze problem"}],
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status, resp) = post_json(&router, names::PATH_V1_CHAT_COMPLETIONS, payload_budget).await;
    assert_eq!(status, StatusCode::OK, "OpenAI budget request must succeed");
    assert!(resp["choices"][0]["message"]["content"].is_string());

    let recorded = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded.thinking_tokens_emitted, 8,
        "OpenAI: 8-token budget must force close marker after exactly 8 thinking tokens"
    );
    assert_eq!(recorded.close_forced_at_step, Some(8));

    // B: 8-token budget via `reasoning_effort: "8"`
    let payload_effort_num = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "analyze problem"}],
        "reasoning_effort": "8",
        "stream": false
    });
    let (status_num, _) =
        post_json(&router, names::PATH_V1_CHAT_COMPLETIONS, payload_effort_num).await;
    assert_eq!(status_num, StatusCode::OK);
    let recorded_num = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_num.thinking_tokens_emitted, 8,
        "OpenAI: reasoning_effort '8' must force close at 8 tokens"
    );

    // C: Request WITHOUT budget thinks longer
    let payload_no_budget = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "analyze problem"}],
        "stream": false
    });
    let (status_unconstrained, _) =
        post_json(&router, names::PATH_V1_CHAT_COMPLETIONS, payload_no_budget).await;
    assert_eq!(status_unconstrained, StatusCode::OK);
    let recorded_unconstrained = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_unconstrained.thinking_tokens_emitted, UNCONSTRAINED_THINKING_STEPS,
        "OpenAI: request without budget must think longer (20 tokens)"
    );

    // D: Model without thinking channel returns HTTP 400 Bad Request
    let non_thinking_backend = ThinkingFixtureBackend::new_non_thinking(NON_THINKING_MODEL);
    let non_thinking_router = build_test_router(Arc::new(non_thinking_backend));
    let payload_bad_model = json!({
        "model": NON_THINKING_MODEL,
        "messages": [{"role": "user", "content": "analyze problem"}],
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status_err, err_body) = post_json(
        &non_thinking_router,
        names::PATH_V1_CHAT_COMPLETIONS,
        payload_bad_model,
    )
    .await;
    assert_eq!(
        status_err,
        StatusCode::BAD_REQUEST,
        "Models without thinking channel must return 400 Bad Request"
    );
    let err_str = err_body.to_string();
    assert!(
        err_str.contains("thinking channel"),
        "Error message must name the missing thinking channel: {err_str}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. llama.cpp Surface (`POST /completion`)
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_llamacpp_reasoning_budget_forces_close_within_limit() {
    let (backend, stats_store) = ThinkingFixtureBackend::new_thinking(THINKING_MODEL);
    let router = build_test_router(Arc::new(backend));

    // A: 8-token budget via `reasoning_budget_tokens: 8`
    let payload_budget = json!({
        "prompt": "solve equation",
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status, resp) = post_json(&router, names::PATH_COMPLETION, payload_budget).await;
    assert_eq!(status, StatusCode::OK, "llama.cpp completion must succeed");
    assert!(resp["content"].is_string());

    let recorded = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded.thinking_tokens_emitted, 8,
        "llama.cpp: reasoning_budget_tokens must force close at 8 tokens"
    );
    assert_eq!(recorded.close_forced_at_step, Some(8));

    // B: 8-token budget via alias `thinking_budget_tokens: 8`
    let payload_alias = json!({
        "prompt": "solve equation",
        "thinking_budget_tokens": 8,
        "stream": false
    });
    let (status_alias, _) = post_json(&router, names::PATH_COMPLETION, payload_alias).await;
    assert_eq!(status_alias, StatusCode::OK);
    let recorded_alias = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_alias.thinking_tokens_emitted, 8,
        "llama.cpp: thinking_budget_tokens alias must force close at 8 tokens"
    );

    // C: Request WITHOUT budget thinks longer
    let payload_no_budget = json!({
        "prompt": "solve equation",
        "stream": false
    });
    let (status_unconstrained, _) =
        post_json(&router, names::PATH_COMPLETION, payload_no_budget).await;
    assert_eq!(status_unconstrained, StatusCode::OK);
    let recorded_unconstrained = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_unconstrained.thinking_tokens_emitted, UNCONSTRAINED_THINKING_STEPS,
        "llama.cpp: request without budget must think longer"
    );

    // D: Model without thinking channel returns HTTP 400 Bad Request
    let non_thinking_backend = ThinkingFixtureBackend::new_non_thinking(NON_THINKING_MODEL);
    let non_thinking_router = build_test_router(Arc::new(non_thinking_backend));
    let payload_bad_model = json!({
        "prompt": "solve equation",
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status_err, err_body) = post_json(
        &non_thinking_router,
        names::PATH_COMPLETION,
        payload_bad_model,
    )
    .await;
    assert_eq!(
        status_err,
        StatusCode::BAD_REQUEST,
        "llama.cpp: models without thinking channel must return 400"
    );
    let err_str = err_body.to_string();
    assert!(
        err_str.contains("thinking channel"),
        "Error message must name the missing thinking channel: {err_str}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Anthropic Surface (`POST /v1/messages`)
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_anthropic_reasoning_budget_forces_close_within_limit() {
    let (backend, stats_store) = ThinkingFixtureBackend::new_thinking(THINKING_MODEL);
    let router = build_test_router(Arc::new(backend));

    // A: 8-token budget via `thinking.budget_tokens: 8`
    let payload_budget = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "solve step by step"}],
        "max_tokens": 128,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 8
        },
        "stream": false
    });
    let (status, resp) = post_json(&router, "/v1/messages", payload_budget).await;
    assert_eq!(status, StatusCode::OK, "Anthropic request must succeed");
    assert_eq!(resp["role"], "assistant");

    let recorded = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded.thinking_tokens_emitted, 8,
        "Anthropic: thinking.budget_tokens must force close at 8 tokens"
    );
    assert_eq!(recorded.close_forced_at_step, Some(8));

    // B: Request WITHOUT budget thinks longer
    let payload_no_budget = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "solve step by step"}],
        "max_tokens": 128,
        "stream": false
    });
    let (status_unconstrained, _) = post_json(&router, "/v1/messages", payload_no_budget).await;
    assert_eq!(status_unconstrained, StatusCode::OK);
    let recorded_unconstrained = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_unconstrained.thinking_tokens_emitted, UNCONSTRAINED_THINKING_STEPS,
        "Anthropic: request without budget must think longer"
    );

    // C: Model without thinking channel returns HTTP 400 Bad Request
    let non_thinking_backend = ThinkingFixtureBackend::new_non_thinking(NON_THINKING_MODEL);
    let non_thinking_router = build_test_router(Arc::new(non_thinking_backend));
    let payload_bad_model = json!({
        "model": NON_THINKING_MODEL,
        "messages": [{"role": "user", "content": "solve step by step"}],
        "max_tokens": 128,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 8
        },
        "stream": false
    });
    let (status_err, err_body) =
        post_json(&non_thinking_router, "/v1/messages", payload_bad_model).await;
    assert_eq!(
        status_err,
        StatusCode::BAD_REQUEST,
        "Anthropic: models without thinking channel must return 400"
    );
    let err_str = err_body.to_string();
    assert!(
        err_str.contains("thinking channel"),
        "Error message must name the missing thinking channel: {err_str}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Ollama Surface (`POST /api/chat` and `POST /api/generate`)
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_ollama_reasoning_budget_forces_close_within_limit() {
    let (backend, stats_store) = ThinkingFixtureBackend::new_thinking(THINKING_MODEL);
    let router = build_test_router(Arc::new(backend));

    // A: 8-token budget via `think: 8` on /api/chat
    let payload_budget_chat = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "compute integral"}],
        "think": 8,
        "stream": false
    });
    let (status_chat, resp_chat) = post_json(&router, "/api/chat", payload_budget_chat).await;
    assert_eq!(status_chat, StatusCode::OK, "Ollama chat must succeed");
    assert!(resp_chat["message"]["content"].is_string());

    let recorded_chat = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_chat.thinking_tokens_emitted, 8,
        "Ollama /api/chat: think: 8 must force close at 8 tokens"
    );
    assert_eq!(recorded_chat.close_forced_at_step, Some(8));

    // B: 8-token budget via string `"8"` on /api/chat
    let payload_str_chat = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "compute integral"}],
        "think": "8",
        "stream": false
    });
    let (status_str, _) = post_json(&router, "/api/chat", payload_str_chat).await;
    assert_eq!(status_str, StatusCode::OK);
    let recorded_str = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_str.thinking_tokens_emitted, 8,
        "Ollama /api/chat: think: '8' must force close at 8 tokens"
    );

    // C: 8-token budget on /api/generate
    let payload_generate = json!({
        "model": THINKING_MODEL,
        "prompt": "compute integral",
        "think": 8,
        "stream": false
    });
    let (status_gen, resp_gen) = post_json(&router, "/api/generate", payload_generate).await;
    assert_eq!(status_gen, StatusCode::OK, "Ollama generate must succeed");
    assert!(resp_gen["response"].is_string());

    let recorded_gen = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_gen.thinking_tokens_emitted, 8,
        "Ollama /api/generate: think: 8 must force close at 8 tokens"
    );

    // D: Request WITHOUT budget thinks longer
    let payload_no_budget = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "compute integral"}],
        "stream": false
    });
    let (status_unconstrained, _) = post_json(&router, "/api/chat", payload_no_budget).await;
    assert_eq!(status_unconstrained, StatusCode::OK);
    let recorded_unconstrained = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    assert_eq!(
        recorded_unconstrained.thinking_tokens_emitted, UNCONSTRAINED_THINKING_STEPS,
        "Ollama: request without budget must think longer"
    );

    // E: Model without thinking channel returns HTTP 400 Bad Request
    let non_thinking_backend = ThinkingFixtureBackend::new_non_thinking(NON_THINKING_MODEL);
    let non_thinking_router = build_test_router(Arc::new(non_thinking_backend));
    let payload_bad_model = json!({
        "model": NON_THINKING_MODEL,
        "messages": [{"role": "user", "content": "compute integral"}],
        "think": 8,
        "stream": false
    });
    let (status_err, err_body) =
        post_json(&non_thinking_router, "/api/chat", payload_bad_model).await;
    assert_eq!(
        status_err,
        StatusCode::BAD_REQUEST,
        "Ollama: models without thinking channel must return 400"
    );
    let err_str = err_body.to_string();
    assert!(
        err_str.contains("thinking channel"),
        "Error message must name the missing thinking channel: {err_str}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. UTF-8 Continuation Limit Test
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_reasoning_budget_utf8_continuation_limit_allows_completion() {
    // Split UTF-8 on step 7 (the 8th thinking token)
    let (backend, stats_store) =
        ThinkingFixtureBackend::new_thinking_with_utf8_split(THINKING_MODEL, 7);
    let router = build_test_router(Arc::new(backend));

    let payload = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "multibyte utf8 test"}],
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status, _) = post_json(&router, names::PATH_V1_CHAT_COMPLETIONS, payload).await;
    assert_eq!(status, StatusCode::OK);

    let recorded = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    let max_allowed = 8 + usize::from(MAX_UTF8_CONTINUATION_TOKENS);
    assert!(
        recorded.thinking_tokens_emitted <= max_allowed,
        "Thinking must close within 8 tokens plus UTF-8 continuation limit (8..={max_allowed}), was {}",
        recorded.thinking_tokens_emitted
    );
    assert!(
        recorded.thinking_tokens_emitted >= 8,
        "Must consume at least 8 thinking tokens before forcing"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Gate R Verification: Never attach budget to ThinkingDfa
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn test_gate_r_budget_not_attached_never_forces_close() {
    let (backend, stats_store) = ThinkingFixtureBackend::new_thinking(THINKING_MODEL);
    // Explicitly simulate Gate R: budget is never attached to ThinkingDfa
    backend.set_gate_r_detach_budget(true);
    let router = build_test_router(Arc::new(backend));

    let payload = json!({
        "model": THINKING_MODEL,
        "messages": [{"role": "user", "content": "gate r check"}],
        "reasoning_budget_tokens": 8,
        "stream": false
    });
    let (status, _) = post_json(&router, names::PATH_V1_CHAT_COMPLETIONS, payload).await;
    assert_eq!(status, StatusCode::OK);

    let recorded = stats_store
        .lock()
        .expect("mutex")
        .clone()
        .expect("recorded stats");
    // Under Gate R, the close marker was NEVER forced at 8 tokens; it thought for full unconstrained 20 tokens!
    assert_eq!(
        recorded.thinking_tokens_emitted, UNCONSTRAINED_THINKING_STEPS,
        "Gate R verification: without budget attached to ThinkingDfa, close marker is NOT forced at 8 tokens"
    );
    let max_budget_limit = 8 + usize::from(MAX_UTF8_CONTINUATION_TOKENS);
    assert!(
        recorded.thinking_tokens_emitted > max_budget_limit,
        "Gate R: when budget is unattached, thinking MUST exceed 8 + continuation limit ({max_budget_limit})"
    );
}

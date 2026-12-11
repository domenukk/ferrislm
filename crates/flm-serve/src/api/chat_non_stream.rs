//! Non-streaming handler for chat completions.
//!
//! Enforces `docs/design/serve.md` (§6.5, §6.6) and TODO L14.8: executes full generation,
//! extracts tool call payloads, and serializes `OpenAI` JSON response envelope.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::response::{IntoResponse, Json, Response};
use flm_agent::{ParsedToolCall, parse_tool_calls};

use crate::{
    api::{
        dto::{
            ChatChoice, ChatCompletionMessageToolCall, ChatCompletionResponse, ChatResponseMessage,
            FunctionCallPayload, UsageInfo,
        },
        prep::PreparedChat,
    },
    detokenize::Utf8ByteDecoder,
    error::ApiError,
    names,
    state::AppState,
};

const MILLIS_PER_SEC: f64 = 1000.0;

struct NonStreamInferenceOutcome {
    raw_output: String,
    completion_tokens: usize,
    first_token_instant: Option<std::time::Instant>,
    sample_outputs: Option<Vec<flm_common::sampling::SampleOutput>>,
    prefilled_tokens: Option<usize>,
}

fn truncate_at_trailing_stop_sequence(
    accumulated: &mut String,
    prev_len: usize,
    stop_sequences: &[String],
) -> bool {
    for stop_seq in stop_sequences {
        if stop_seq.is_empty() {
            continue;
        }
        let raw_window_start = prev_len.saturating_sub(stop_seq.len());
        let window_start = accumulated.floor_char_boundary(raw_window_start);
        if let Some(window) = accumulated.get(window_start..)
            && let Some(rel_idx) = window.find(stop_seq.as_str())
        {
            accumulated.truncate(window_start.saturating_add(rel_idx));
            return true;
        }
    }
    false
}

fn execute_blocking_inference(
    state: &Arc<AppState>,
    backend: &Arc<dyn crate::backend::InferenceBackend>,
    prep: &PreparedChat,
    mut prefill_slot_permit: Option<crate::backend::PrefillTurnSlotPermit>,
    caller_cancelled: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<NonStreamInferenceOutcome, String> {
    let mut decoder = Utf8ByteDecoder::new();
    let mut accumulated = String::new();
    let mut token_count = 0usize;
    let mut first_token_instant: Option<std::time::Instant> = None;
    let max_tokens = prep.max_tokens;
    let stop_sequences = &prep.stop_sequences;

    let mut cb = |token_str: &str, token_id: u32| {
        if token_id == u32::MAX
            || caller_cancelled.load(std::sync::atomic::Ordering::Acquire)
            || state.is_shutting_down()
        {
            return Ok(false);
        }
        if first_token_instant.is_none() {
            first_token_instant = Some(std::time::Instant::now());
            prefill_slot_permit = None;
        }
        token_count = token_count.saturating_add(1);
        if let Some(piece) = decoder.feed_token(token_str) {
            let prev_len = accumulated.len();
            accumulated.push_str(&piece);
            if truncate_at_trailing_stop_sequence(&mut accumulated, prev_len, stop_sequences) {
                return Ok(false);
            }
        }
        Ok(token_count < max_tokens)
    };

    let thinking_dfa = if crate::api::reasoning_budget::model_has_thinking_channel(backend.as_ref())
    {
        Some(
            crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                prep.reasoning_budget,
                backend.as_ref(),
            ),
        )
    } else {
        None
    };

    crate::inference::clear_current_turn_sample_outputs();
    crate::inference::clear_current_turn_prefilled_tokens();
    let result = crate::inference::with_active_tenant_scope(prep.tenant_scope.as_deref(), || {
        crate::api::reasoning_budget::with_active_thinking_dfa(thinking_dfa, || {
            crate::inference::with_active_schema_constraint(prep.schema_constraint.as_ref(), || {
                crate::inference::with_active_lora_context(
                    &state.lora_manager,
                    prep.lora.as_deref(),
                    || {
                        crate::inference::with_active_sampling_params(&prep.sampling_params, || {
                            backend.generate_stream_with_plan(
                                &prep.prompt,
                                &crate::backend::StreamGenerationOptions {
                                    prompt_plan: &prep.prompt_plan,
                                    config: Some(&prep.cfg),
                                    max_tokens: Some(max_tokens),
                                    seed: prep.seed,
                                    greedy: prep.sampling_mode.is_greedy(),
                                    tools: &[],
                                    tool_choice: None,
                                    session_id: prep.session_id.as_deref(),
                                },
                                &mut cb,
                            )
                        })
                    },
                )
            })
        })
    });
    let sample_outputs = crate::inference::take_current_turn_sample_outputs();
    let prefilled_tokens = crate::inference::take_current_turn_prefilled_tokens();

    if let Some(tail) = decoder.flush() {
        let prev_len = accumulated.len();
        accumulated.push_str(&tail);
        if truncate_at_trailing_stop_sequence(&mut accumulated, prev_len, stop_sequences) {
            tracing::trace!("Truncated trailing stop sequence after UTF-8 decoder flush");
        }
    }

    match result {
        Ok(full_output) => {
            tracing::trace!(
                output_len = full_output.len(),
                "Non-streaming generation completed"
            );
            Ok(NonStreamInferenceOutcome {
                raw_output: accumulated,
                completion_tokens: token_count,
                first_token_instant,
                sample_outputs,
                prefilled_tokens,
            })
        }
        Err(e) => Err(e),
    }
}

async fn run_inference_worker(
    state: &Arc<AppState>,
    prep: &mut PreparedChat,
) -> Result<NonStreamInferenceOutcome, ApiError> {
    struct CallerDropAbortGuard {
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        completed: bool,
    }

    impl Drop for CallerDropAbortGuard {
        fn drop(&mut self) {
            if !self.completed {
                self.cancelled
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    let caller_cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut abort_guard = CallerDropAbortGuard {
        cancelled: Arc::clone(&caller_cancelled),
        completed: false,
    };

    let state_for_worker = Arc::clone(state);
    let backend = prep
        .resolved_backend
        .as_ref()
        .map_or_else(|| Arc::clone(&state.backend), Arc::clone);
    let prefill_slot_permit = prep.prefill_slot_permit.take();
    let prep_clone = prep.clone();

    let gen_res = tokio::task::spawn_blocking(move || {
        execute_blocking_inference(
            &state_for_worker,
            &backend,
            &prep_clone,
            prefill_slot_permit,
            &caller_cancelled,
        )
    })
    .await
    .map_err(|e| {
        ApiError::internal(
            format!("Inference worker task failed: {e}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })?;
    abort_guard.completed = true;

    gen_res.map_err(|e| {
        ApiError::internal(
            format!("Generation stream failed: {e}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })
}

/// Extracts `<think>...</think>` tags from output text, returning `(reasoning_content, clean_text)`.
#[must_use]
pub fn extract_thinking_tags(text: &str) -> (Option<String>, String) {
    extract_thinking_tags_with_initial(text, false)
}

/// Extracts `<think>...</think>` tags from output text, optionally handling an implicitly opened
/// leading `<think>` emitted by the prompt template (`HIGH-2`).
#[must_use]
pub fn extract_thinking_tags_with_initial(
    text: &str,
    prompt_opened_think: bool,
) -> (Option<String>, String) {
    if prompt_opened_think && !text.trim_start().starts_with(names::TAG_THINK_START) {
        if let Some(end_idx) = text.find(names::TAG_THINK_END) {
            let leading_reasoning = text.get(..end_idx).unwrap_or("");
            let after_end = text
                .get(end_idx.saturating_add(names::TAG_THINK_END.len())..)
                .unwrap_or("");
            let (extra_reasoning, tail_clean) = extract_thinking_tags(after_end);
            let mut combined = leading_reasoning.trim().to_owned();
            if let Some(extra) = extra_reasoning {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&extra);
            }
            let reasoning_opt = (!combined.is_empty()).then_some(combined);
            let clean = tail_clean.trim_start_matches('\n').to_owned();
            return (reasoning_opt, clean);
        }
        let trimmed = text.trim();
        let reasoning_opt = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        return (reasoning_opt, String::new());
    }

    let mut reasoning = String::new();
    let mut clean_text = String::new();
    let mut cursor = 0;
    let mut found_think = false;

    while let Some(start_rel) = text
        .get(cursor..)
        .and_then(|r| r.find(names::TAG_THINK_START))
    {
        found_think = true;
        let start_pos = cursor.saturating_add(start_rel);
        if let Some(prefix) = text.get(cursor..start_pos) {
            clean_text.push_str(prefix);
        }
        let after_start = start_pos.saturating_add(names::TAG_THINK_START.len());
        if let Some(end_rel) = text
            .get(after_start..)
            .and_then(|r| r.find(names::TAG_THINK_END))
        {
            let end_pos = after_start.saturating_add(end_rel);
            let raw_reasoning = text.get(after_start..end_pos).unwrap_or("");
            reasoning.push_str(raw_reasoning);
            cursor = end_pos.saturating_add(names::TAG_THINK_END.len());
        } else {
            let raw_reasoning = text.get(after_start..).unwrap_or("");
            reasoning.push_str(raw_reasoning);
            cursor = text.len();
            break;
        }
    }

    if !found_think {
        return (None, text.to_owned());
    }

    if let Some(tail) = text.get(cursor..) {
        clean_text.push_str(tail);
    }

    let reasoning_trimmed = reasoning.trim();
    let reasoning_opt = if reasoning_trimmed.is_empty() {
        None
    } else {
        Some(reasoning_trimmed.to_owned())
    };

    let cleaned = clean_text.trim_start_matches('\n');
    (reasoning_opt, cleaned.to_owned())
}

fn build_tool_call_payloads(
    mut parsed_calls: Vec<ParsedToolCall>,
    allow_parallel: bool,
) -> Vec<ChatCompletionMessageToolCall> {
    if !allow_parallel && parsed_calls.len() > 1 {
        parsed_calls.truncate(1);
    }
    parsed_calls
        .into_iter()
        .map(|c| {
            let arguments = match serde_json::to_string(&c.arguments) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("Failed to serialize tool arguments: {e}");
                    c.arguments_raw
                }
            };
            ChatCompletionMessageToolCall {
                id: c.id.as_str().to_owned(),
                tool_type: names::TOOL_TYPE_FUNCTION.to_owned(),
                function: FunctionCallPayload {
                    name: c.name,
                    arguments,
                },
            }
        })
        .collect()
}

/// Sanitize non-streaming assistant output and extract optional reasoning content.
///
/// Routes raw non-streaming assistant output through [`flm_agent::StreamingToolParser`] and `<think>` tag
/// stripping, suppressing `reasoning_content` (`None`) whenever `thinking == ThinkingOption::Off` (`SEC-05`, `L85.B.6`).
#[must_use]
pub fn sanitize_non_stream_assistant_output(
    raw_output: &str,
    thinking: flm_tokenizer::chat_template::ThinkingOption,
) -> (Option<String>, String) {
    sanitize_non_stream_assistant_output_with_prompt_think(raw_output, thinking, false)
}

/// Sanitize non-streaming assistant output with explicit knowledge of whether the prompt ended with
/// an unclosed opening thinking tag such as `assistant<|role_sep|>\n<think>` (`HIGH-2`).
#[must_use]
pub fn sanitize_non_stream_assistant_output_with_prompt_think(
    raw_output: &str,
    thinking: flm_tokenizer::chat_template::ThinkingOption,
    prompt_opened_think: bool,
) -> (Option<String>, String) {
    let mut parser =
        flm_agent::StreamingToolParser::new().with_initial_thinking(prompt_opened_think);
    let mut events = parser.push(raw_output);
    events.extend(parser.finish());

    let mut parser_reasoning = String::new();
    let mut parser_content = String::new();
    for ev in events {
        match ev {
            flm_agent::StreamEvent::Reasoning(r) => parser_reasoning.push_str(&r),
            flm_agent::StreamEvent::Content(c) => parser_content.push_str(&c),
            flm_agent::StreamEvent::ToolCall(_) => {}
        }
    }

    let (tag_reasoning, stripped_text) =
        extract_thinking_tags_with_initial(raw_output, prompt_opened_think);
    let clean_text = if stripped_text.contains(names::TAG_THINK_START)
        || stripped_text.contains(names::TAG_THINK_END)
    {
        parser_content.trim_start_matches('\n').to_owned()
    } else {
        stripped_text
    };

    if thinking == flm_tokenizer::chat_template::ThinkingOption::Off {
        return (None, clean_text);
    }

    let reasoning_opt = tag_reasoning.or_else(|| {
        let trimmed = parser_reasoning.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    });
    (reasoning_opt, clean_text)
}

pub(crate) fn infer_thinking_from_prompt(
    prompt: &str,
) -> flm_tokenizer::chat_template::ThinkingOption {
    const TAG_PAIRS: &[(&str, &str)] = &[
        (names::TAG_THINK_START, names::TAG_THINK_END),
        ("<|thought>", "<thought|>"),
        ("<|thought\n", "<thought|>"),
        ("[THINK]", "[/THINK]"),
        ("<｜begin▁of▁thought｜>", "<｜end▁of▁thought｜>"),
    ];
    for &(open_tag, close_tag) in TAG_PAIRS {
        if let Some(last_open) = prompt.rfind(open_tag) {
            let after_open = &prompt[last_open + open_tag.len()..];
            if !after_open.contains(close_tag) {
                return flm_tokenizer::chat_template::ThinkingOption::On;
            }
        }
    }
    flm_tokenizer::chat_template::ThinkingOption::Off
}

fn extract_structured_dialect_response_payload(
    prep: &PreparedChat,
    parsed_reasoning: Option<String>,
    clean_text: String,
    tool_deltas: Vec<flm_agent::ToolCallDelta>,
    preserve_reasoning_when_off: bool,
) -> (
    Option<String>,
    Option<String>,
    Option<Vec<ChatCompletionMessageToolCall>>,
    String,
) {
    let reasoning_content = if !preserve_reasoning_when_off
        && prep.thinking == flm_tokenizer::chat_template::ThinkingOption::Off
    {
        None
    } else {
        parsed_reasoning
    };
    if !prep.tool_policy.is_enabled() || tool_deltas.is_empty() {
        let content_opt = if clean_text.is_empty() && reasoning_content.is_some() {
            None
        } else {
            Some(clean_text)
        };
        return (
            content_opt,
            reasoning_content,
            None,
            names::FINISH_REASON_STOP.to_owned(),
        );
    }
    let parsed_calls: Vec<ParsedToolCall> = tool_deltas
        .into_iter()
        .filter_map(|delta| {
            let name = delta.name?;
            let arguments = delta
                .parsed_arguments
                .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
            Some(ParsedToolCall {
                id: delta.id,
                index: delta.index,
                name,
                arguments_raw: delta.arguments_buffer,
                arguments,
                was_repaired: false,
            })
        })
        .collect();
    if parsed_calls.is_empty() {
        let content_opt = if clean_text.is_empty() && reasoning_content.is_some() {
            None
        } else {
            Some(clean_text)
        };
        return (
            content_opt,
            reasoning_content,
            None,
            names::FINISH_REASON_STOP.to_owned(),
        );
    }
    let calls = build_tool_call_payloads(parsed_calls, prep.tool_policy.allows_parallel());
    let trimmed = clean_text.trim();
    let content_opt = (!trimmed.is_empty()).then(|| trimmed.to_owned());
    (
        content_opt,
        reasoning_content,
        Some(calls),
        names::FINISH_REASON_TOOL_CALLS.to_owned(),
    )
}

fn extract_response_payload(
    prep: &PreparedChat,
    raw_output: &str,
    dialect: flm_agent::ParserDialect,
) -> (
    Option<String>,
    Option<String>,
    Option<Vec<ChatCompletionMessageToolCall>>,
    String,
) {
    if dialect == flm_agent::ParserDialect::Inkling2Json {
        let (parsed_reasoning, clean_text, tool_deltas) =
            flm_agent::parser::parse_inkling2_complete(raw_output);
        return extract_structured_dialect_response_payload(
            prep,
            parsed_reasoning,
            clean_text,
            tool_deltas,
            false,
        );
    }
    if dialect == flm_agent::ParserDialect::Harmony {
        let fn_map = flm_agent::parser::FunctionNameMap::from_tools(&prep.tool_specs);
        let (parsed_reasoning, clean_text, tool_deltas) =
            flm_agent::parser::parse_harmony_complete(raw_output, &fn_map);
        return extract_structured_dialect_response_payload(
            prep,
            parsed_reasoning,
            clean_text,
            tool_deltas,
            true,
        );
    }
    let prompt_opened_think = infer_thinking_from_prompt(&prep.prompt)
        == flm_tokenizer::chat_template::ThinkingOption::On;
    let effective_thinking = if prompt_opened_think {
        flm_tokenizer::chat_template::ThinkingOption::On
    } else {
        prep.thinking
    };
    let (reasoning_content, stripped_text) = sanitize_non_stream_assistant_output_with_prompt_think(
        raw_output,
        effective_thinking,
        prompt_opened_think,
    );

    if !prep.tool_policy.is_enabled() {
        let content_opt = if stripped_text.is_empty() && reasoning_content.is_some() {
            None
        } else {
            Some(stripped_text)
        };
        return (
            content_opt,
            reasoning_content,
            None,
            names::FINISH_REASON_STOP.to_owned(),
        );
    }

    let (clean_text, parsed_calls) = parse_tool_calls(&stripped_text);
    if parsed_calls.is_empty() {
        let content_opt = if clean_text.is_empty() && reasoning_content.is_some() {
            None
        } else {
            Some(clean_text)
        };
        (
            content_opt,
            reasoning_content,
            None,
            names::FINISH_REASON_STOP.to_owned(),
        )
    } else {
        let calls = build_tool_call_payloads(parsed_calls, prep.tool_policy.allows_parallel());
        let trimmed = clean_text.trim();
        let content_opt = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        (
            content_opt,
            reasoning_content,
            Some(calls),
            names::FINISH_REASON_TOOL_CALLS.to_owned(),
        )
    }
}

fn attach_non_stream_response_headers(
    http_resp: &mut Response,
    state: &AppState,
    prep: &PreparedChat,
    total_tokens: usize,
    resolved_session: &str,
    cached_prefix_tokens: Option<usize>,
) {
    if let Some(ref auth_key) = prep.authenticated_key {
        let total_u64 = u64::try_from(total_tokens).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "total_tokens u64 conversion overflow");
            0
        });
        let usage_dto = state.quota_tracker.record_tokens(auth_key, total_u64);
        match http::HeaderValue::try_from(auth_key.name.as_str()) {
            Ok(val) => {
                http_resp
                    .headers_mut()
                    .insert(http::HeaderName::from_static("x-flm-client-name"), val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid x-flm-client-name header value");
            }
        }
        match http::HeaderValue::try_from(usage_dto.total_tokens_used.to_string()) {
            Ok(val) => {
                http_resp.headers_mut().insert(
                    http::HeaderName::from_static("x-flm-quota-used-tokens"),
                    val,
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid x-flm-quota-used-tokens header value");
            }
        }
        if let Some(rem) = usage_dto
            .remaining_total_tokens
            .or(usage_dto.remaining_daily_tokens)
        {
            match http::HeaderValue::try_from(rem.to_string()) {
                Ok(val) => {
                    http_resp.headers_mut().insert(
                        http::HeaderName::from_static("x-flm-quota-remaining-tokens"),
                        val,
                    );
                }
                Err(err) => {
                    tracing::debug!(error = %err, "invalid x-flm-quota-remaining-tokens header value");
                }
            }
        }
    }
    if let Some(ref tenant_id) = prep.tenant_scope {
        match http::HeaderValue::try_from(tenant_id.as_str()) {
            Ok(val) => {
                http_resp.headers_mut().insert(
                    http::HeaderName::from_static(crate::server::HEADER_TENANT_ID),
                    val,
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid tenant header value");
            }
        }
    }
    match http::HeaderValue::try_from(resolved_session) {
        Ok(val) => {
            http_resp.headers_mut().insert(
                http::HeaderName::from_static(names::HEADER_FLM_SESSION),
                val,
            );
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed to create session header value");
        }
    }
    let cached_tokens_count = match cached_prefix_tokens.as_ref() {
        Some(&val) => val,
        None => 0,
    };
    match http::HeaderValue::try_from(cached_tokens_count.to_string()) {
        Ok(cached_val) => {
            http_resp.headers_mut().insert(
                http::HeaderName::from_static(names::HEADER_FLM_CACHED_TOKENS),
                cached_val,
            );
        }
        Err(err) => {
            tracing::debug!(error = %err, "invalid cached tokens header value");
        }
    }
}

fn compute_non_stream_timings(
    state: &AppState,
    prep: &PreparedChat,
    completion_tokens: usize,
    ttft_ms: f64,
    predicted_ms: f64,
) -> (
    Option<usize>,
    Option<crate::api::dto::PromptTokensDetails>,
    crate::api::dto::ResponseTimings,
) {
    let active_backend: &dyn crate::backend::InferenceBackend =
        prep.resolved_backend.as_deref().unwrap_or(&*state.backend);
    let cached_prefix_tokens = prep
        .cached_prefix_tokens
        .or_else(|| active_backend.last_cached_prefix_tokens(prep.session_id.as_deref()));
    let cache_n = if let Some(hits) = cached_prefix_tokens {
        state.track_prefix_reuse(hits);
        hits
    } else {
        if prep.session_id.is_some() {
            state.track_prefix_miss();
        }
        0
    };
    let prompt_tokens_details =
        cached_prefix_tokens.map(|hits| crate::api::dto::PromptTokensDetails {
            cached_tokens: Some(hits),
        });
    let prompt_n = prep.prompt_tokens_count.saturating_sub(cache_n);
    let draft_n = usize::try_from(state.spec_draft_tokens_total()).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "draft_n usize conversion overflow");
        0
    });
    let draft_n_accepted =
        usize::try_from(state.spec_accepted_tokens_total()).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "draft_n_accepted usize conversion overflow");
            0
        });
    let timings = crate::api::dto::ResponseTimings::from_counts(
        cache_n,
        prompt_n,
        ttft_ms,
        completion_tokens,
        predicted_ms,
        draft_n,
        draft_n_accepted,
    );
    state.record_turn_timings(&timings, 0.0);
    (cached_prefix_tokens, prompt_tokens_details, timings)
}

fn record_non_stream_generation_metrics(
    state: &AppState,
    completion_tokens: usize,
    start_instant: std::time::Instant,
    first_token_instant: Option<std::time::Instant>,
    end_instant: std::time::Instant,
) -> (f64, f64) {
    if completion_tokens == 0 {
        return (0.0, 0.0);
    }
    let Some(t_first) = first_token_instant else {
        return (0.0, 0.0);
    };
    let ttft_ms = t_first
        .saturating_duration_since(start_instant)
        .as_secs_f64()
        * MILLIS_PER_SEC;
    let decode_ms = end_instant.saturating_duration_since(t_first).as_secs_f64() * MILLIS_PER_SEC;
    let bounded_tokens = u32::try_from(completion_tokens).unwrap_or_else(|err| {
        tracing::debug!(error = %err, "completion_tokens u32 conversion overflow");
        u32::MAX
    });
    let generated_f64 = f64::from(bounded_tokens);
    let itl_ms = if decode_ms > 0.0 {
        decode_ms / generated_f64
    } else {
        0.0
    };
    let decode_secs = decode_ms / MILLIS_PER_SEC;
    let tps = if decode_secs > 0.0 {
        generated_f64 / decode_secs
    } else {
        0.0
    };
    state.record_generation_metrics(ttft_ms, itl_ms, tps);
    (ttft_ms, decode_ms)
}

/// Execute non-streaming chat completion and assemble JSON response payload.
///
/// # Errors
/// Returns [`ApiError`] if inference execution or generation fails.
pub async fn non_stream_chat_completion(
    state: Arc<AppState>,
    prep: PreparedChat,
) -> Result<Response, ApiError> {
    let (resp, _sample_outputs) = non_stream_chat_completion_with_outputs(state, prep).await?;
    Ok(resp)
}

/// Execute non-streaming chat completion and return both the HTTP [`Response`] and the
/// per-request [`flm_common::sampling::SampleOutput`] vector captured on this turn (`B-09`).
///
/// # Errors
/// Returns [`ApiError`] if inference execution or generation fails.
pub async fn non_stream_chat_completion_with_outputs(
    state: Arc<AppState>,
    mut prep: PreparedChat,
) -> Result<(Response, Option<Vec<flm_common::sampling::SampleOutput>>), ApiError> {
    struct RequestLifecycleGuard {
        state: Arc<AppState>,
    }

    impl Drop for RequestLifecycleGuard {
        fn drop(&mut self) {
            self.state.track_request_end();
        }
    }

    state.track_request_start();
    let _request_guard = RequestLifecycleGuard {
        state: Arc::clone(&state),
    };
    let mut kv_reservation = state.reserve_active_kv_tokens(prep.prompt_tokens_count);
    state.track_prompt_tokens(prep.prompt_tokens_count);
    let start_instant = std::time::Instant::now();

    let outcome = run_inference_worker(&state, &mut prep).await?;
    let end_instant = std::time::Instant::now();
    if let Some(actual_prompt_tokens) = outcome.prefilled_tokens
        && actual_prompt_tokens > 0
    {
        if actual_prompt_tokens > prep.prompt_tokens_count {
            let delta = actual_prompt_tokens.saturating_sub(prep.prompt_tokens_count);
            kv_reservation.add_tokens(delta);
            state.track_prompt_tokens(delta);
        }
        prep.prompt_tokens_count = actual_prompt_tokens;
    }
    let completion_tokens = outcome.completion_tokens;
    let sample_outputs = outcome.sample_outputs;
    kv_reservation.add_tokens(completion_tokens);

    let (ttft_ms, decode_ms) = record_non_stream_generation_metrics(
        &state,
        completion_tokens,
        start_instant,
        outcome.first_token_instant,
        end_instant,
    );

    let active_backend: &dyn crate::backend::InferenceBackend =
        prep.resolved_backend.as_deref().unwrap_or(&*state.backend);
    let dialect = match active_backend.chat_template_style() {
        Ok(style) => style.parser_dialect(),
        Err(err) => {
            tracing::debug!(error = %err, "chat_template_style unavailable for non-stream response parser");
            flm_agent::ParserDialect::Standard
        }
    };
    let (content, reasoning_content, tool_calls, mut finish_reason) =
        extract_response_payload(&prep, &outcome.raw_output, dialect);
    if completion_tokens >= prep.max_tokens && tool_calls.as_ref().is_none_or(Vec::is_empty) {
        names::FINISH_REASON_LENGTH.clone_into(&mut finish_reason);
    }

    let total_tokens = prep.prompt_tokens_count.saturating_add(completion_tokens);
    let resolved_session = prep
        .session_id
        .as_deref()
        .unwrap_or(prep.completion_id.as_str())
        .to_owned();

    let (cached_prefix_tokens, prompt_tokens_details, timings) =
        compute_non_stream_timings(&state, &prep, completion_tokens, ttft_ms, decode_ms);

    let multimodal_out = match crate::api::chat_multimodal_out::synthesize_chat_multimodal_outputs(
        Arc::clone(&state),
        prep.clone(),
        outcome.raw_output,
        content,
    )
    .await?
    {
        crate::api::chat_multimodal_out::ChatMultimodalOutcome::Ready(out) => out,
        crate::api::chat_multimodal_out::ChatMultimodalOutcome::ErrorResponse(resp) => {
            return Ok((resp, sample_outputs));
        }
    };

    let response = ChatCompletionResponse {
        id: prep.completion_id.clone(),
        object: names::OBJECT_CHAT_COMPLETION.to_owned(),
        created: prep.now,
        model: prep.chosen_model.clone(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: crate::api::dto::Role::Assistant,
                content: multimodal_out.cleaned_text,
                reasoning_content,
                tool_calls,
                audio: multimodal_out.audio,
                images: multimodal_out.images,
            },
            finish_reason: match finish_reason.as_str() {
                "length" => crate::api::dto::FinishReason::Length,
                "tool_calls" => crate::api::dto::FinishReason::ToolCalls,
                _ => crate::api::dto::FinishReason::Stop,
            },
        }],
        usage: UsageInfo {
            prompt_tokens: prep.prompt_tokens_count,
            completion_tokens,
            total_tokens,
            prompt_tokens_details,
        },
        timings: Some(timings),
    };

    state.track_completion_tokens(completion_tokens);

    let mut http_resp = Json(response).into_response();
    attach_non_stream_response_headers(
        &mut http_resp,
        &state,
        &prep,
        total_tokens,
        &resolved_session,
        cached_prefix_tokens,
    );

    Ok((http_resp, sample_outputs))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{body::Body, http::Request};
    use flm_common::GenerationConfig;
    use tower::ServiceExt;

    use crate::{
        backend::InferenceBackend, config::ServeConfig, router::build_router, state::AppState,
    };

    #[derive(Debug)]
    struct UncachedTestBackend {
        model: String,
    }

    impl InferenceBackend for UncachedTestBackend {
        fn model_name(&self) -> &str {
            &self.model
        }

        fn chat_template_style(
            &self,
        ) -> Result<crate::backend::ChatTemplateStyle, crate::backend::ChatTemplateStyleError>
        {
            Ok(crate::backend::ChatTemplateStyle::Bailing)
        }

        fn model_descriptor(&self) -> crate::backend::ModelDescriptor {
            crate::backend::ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            None
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1, 2, 3])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok("test reply".to_owned())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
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
            let cont = callback("test reply", 1)?;
            assert!(cont, "callback should continue");
            Ok("test reply".to_owned())
        }

        fn adapter_name(&self) -> String {
            crate::names::MOCK_ADAPTER_NAME.to_owned()
        }
    }

    #[tokio::test]
    async fn test_uncached_chat_completion_omits_prompt_tokens_details() {
        let backend = Arc::new(UncachedTestBackend {
            model: "flm-test".to_owned(),
        });
        let state = Arc::new(AppState::new(backend, ServeConfig::default()));
        let app = build_router(state);

        let payload = crate::api::dto::ChatCompletionRequest {
            model: Some("flm-test".to_owned()),
            messages: vec![crate::api::dto::IncomingChatMessage::user(
                "Hello uncached world",
            )],
            max_tokens: Some(8),
            ..crate::api::dto::ChatCompletionRequest::default()
        };
        let body = serde_json::to_string(&payload).expect("serialize request");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-flm-session", "session-uncached-1")
            .body(Body::from(body))
            .expect("build request");

        let resp = app.oneshot(req).await.expect("oneshot");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 65536)
            .await
            .expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("parse json");

        assert!(
            json["usage"].is_object(),
            "usage object must be present in response"
        );
        assert!(
            json["usage"].get("prompt_tokens_details").is_none(),
            "uncached request must omit prompt_tokens_details instead of fabricating Some(0): {json}"
        );
    }

    #[test]
    fn test_prompt_opened_think_extracts_reasoning_and_strips_gigachat4_double_newline() {
        let prompt = "system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\n2+2?<|message_sep|>\n\nassistant<|role_sep|>\n<think>";
        assert_eq!(
            super::infer_thinking_from_prompt(prompt),
            flm_tokenizer::chat_template::ThinkingOption::On
        );
        let (reasoning, content) = super::sanitize_non_stream_assistant_output_with_prompt_think(
            "2 plus 2 equals 4.</think>\n\n4",
            flm_tokenizer::chat_template::ThinkingOption::On,
            true,
        );
        assert_eq!(reasoning.as_deref(), Some("2 plus 2 equals 4."));
        assert_eq!(content, "4");

        let (unclosed_r, unclosed_c) =
            super::sanitize_non_stream_assistant_output_with_prompt_think(
                "still reasoning when truncated",
                flm_tokenizer::chat_template::ThinkingOption::On,
                true,
            );
        assert_eq!(
            unclosed_r.as_deref(),
            Some("still reasoning when truncated")
        );
        assert_eq!(unclosed_c, "");

        let mut kwargs = std::collections::HashMap::new();
        kwargs.insert("reasoning".to_owned(), serde_json::Value::Bool(false));
        let req_off = crate::api::dto::ChatCompletionRequest {
            chat_template_kwargs: Some(kwargs),
            ..crate::api::dto::ChatCompletionRequest::default()
        };
        assert_eq!(req_off.effective_enable_thinking(), Some(false));

        let mut kwargs_on = std::collections::HashMap::new();
        kwargs_on.insert("reasoning".to_owned(), serde_json::Value::Bool(true));
        let req_on = crate::api::dto::ChatCompletionRequest {
            chat_template_kwargs: Some(kwargs_on),
            ..crate::api::dto::ChatCompletionRequest::default()
        };
        assert_eq!(req_on.effective_enable_thinking(), Some(true));
    }
}

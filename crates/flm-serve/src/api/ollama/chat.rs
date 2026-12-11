//! Ollama chat endpoint handler.
//!
//! Handles `POST /api/chat` with honest timing telemetry and explicit error logging.

#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{Instant, SystemTime},
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use flm_agent::{StreamEvent, StreamingToolParser};
use flm_tokenizer::{ToolSpec, chat_template::ThinkingOption};

use crate::{
    api::{
        chat_non_stream::infer_thinking_from_prompt,
        dto::{IncomingChatMessage, IncomingContentPart, IncomingMessageContent},
        ollama::{
            chat_stream::stream_ollama_chat,
            dto::{
                OllamaChatMessage, OllamaChatRequest, OllamaChatResponse, OllamaThinkValue,
                OllamaToolCall, OllamaToolCallFunction, OllamaToolDef,
            },
            iso8601::format_iso8601,
            params::{OllamaGenParams, build_gen_params_for_backend, duration_as_nanos_u64},
            tags::check_model_match,
        },
        prep::{chat_template_for, parse_incoming_roles},
    },
    backend::InferenceBackend,
    error::ApiError,
    names,
    state::AppState,
};

const DONE_REASON_UNLOAD: &str = "unload";
const DONE_REASON_LOAD: &str = "load";
const OPEN_THINK_SUFFIX: &str = "<think>";
const TOOL_CALL_TYPE_FUNCTION: &str = "function";
const DATA_URI_PREFIX: &str = "data:";
const DATA_URI_BASE64_TAG: &str = ";base64";
const URL_SCHEME_HTTP: &str = "http://";
const URL_SCHEME_HTTPS: &str = "https://";
const URL_SCHEME_FILE: &str = "file://";
const ERROR_CODE_UNSUPPORTED_MEDIA_URL: &str = "unsupported_media_url";

fn convert_ollama_tools(tools: Option<&[OllamaToolDef]>) -> Vec<ToolSpec> {
    let Some(defs) = tools else {
        return Vec::new();
    };
    defs.iter().map(OllamaToolDef::to_tool_spec).collect()
}

fn resolve_authenticated_ollama_key(
    state: &AppState,
    auth_ext: Option<&axum::Extension<crate::auth_keys::AuthenticatedClient>>,
) -> Option<crate::auth_keys::NamedApiKey> {
    let axum::Extension(client) = auth_ext?;
    match state.key_ring() {
        Ok(ring) => ring.find_by_client(client).cloned(),
        Err(err) => {
            tracing::debug!(error = %err, "Failed to read key ring for Ollama chat policy check");
            None
        }
    }
}

fn enforce_ollama_model_policy(
    named_key: &crate::auth_keys::NamedApiKey,
    requested_model: Option<&str>,
    current_model: &str,
    is_alias: bool,
) -> Result<(), ApiError> {
    if named_key.quota.allowed_models.is_empty() {
        return Ok(());
    }
    let candidate = requested_model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(current_model);
    let permitted = named_key.quota.allowed_models.iter().any(|allowed| {
        allowed.eq_ignore_ascii_case(candidate)
            || (is_alias && allowed.eq_ignore_ascii_case(current_model))
    });
    if !permitted {
        return Err(crate::quota::QuotaViolation::ModelForbidden {
            client_name: named_key.name.clone(),
            model: candidate.to_owned(),
        }
        .into_api_error());
    }
    Ok(())
}

fn build_empty_messages_keep_alive_response(
    state: &Arc<AppState>,
    current_model: &str,
    keep_alive: &crate::api::ollama::dto::OllamaDuration,
) -> Response {
    let is_unload = keep_alive.is_zero();
    crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(state, Some(keep_alive));
    let reason = if is_unload {
        DONE_REASON_UNLOAD
    } else {
        DONE_REASON_LOAD
    };
    let resp = OllamaChatResponse {
        model: current_model.to_owned(),
        created_at: format_iso8601(SystemTime::now()),
        message: OllamaChatMessage {
            role: names::ROLE_ASSISTANT.to_owned(),
            content: String::new(),
            thinking: None,
            images: None,
            tool_calls: None,
        },
        done_reason: Some(reason.to_owned()),
        done: true,
        total_duration: Some(0),
        load_duration: Some(0),
        prompt_eval_count: None,
        prompt_eval_duration: None,
        eval_count: None,
        eval_duration: None,
    };
    Json(resp).into_response()
}

fn decode_ollama_inline_media_bytes(raw: &str) -> Result<Option<Vec<u8>>, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "Ollama chat media attachment payload cannot be empty",
        ));
    }
    match flm_tokenizer::MediaRef::from_hex(trimmed) {
        Ok(_digest) => return Ok(None),
        Err(err) => {
            tracing::trace!(error = %err, "Ollama media payload is not a hex digest");
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with(URL_SCHEME_HTTP)
        || lower.starts_with(URL_SCHEME_HTTPS)
        || lower.starts_with(URL_SCHEME_FILE)
    {
        return Err(ApiError::unprocessable_entity(
            "Remote or file URLs are not supported in Ollama /api/chat media payloads; provide base64 or data:...;base64,... URI",
            Some(ERROR_CODE_UNSUPPORTED_MEDIA_URL),
        ));
    }
    let payload_str = if lower.starts_with(DATA_URI_PREFIX) {
        let Some(idx) = trimmed.find(',') else {
            return Err(ApiError::bad_request(
                "Invalid data URI in Ollama media payload: missing comma separator",
            ));
        };
        let header = trimmed.get(..idx).unwrap_or("");
        if !header.contains(DATA_URI_BASE64_TAG) {
            return Err(ApiError::bad_request(
                "Invalid data URI in Ollama media payload: expected ';base64'",
            ));
        }
        trimmed.get(idx.saturating_add(1)..).unwrap_or("").trim()
    } else {
        trimmed
    };
    let compact: Vec<u8> = payload_str
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if compact.is_empty() {
        return Err(ApiError::bad_request(
            "Ollama chat media base64 payload cannot be empty",
        ));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&compact)
        .or_else(|pad_err| {
            tracing::trace!(error = %pad_err, "Ollama base64 decode failed; trying unpadded");
            base64::engine::general_purpose::STANDARD_NO_PAD.decode(&compact)
        });
    match decoded {
        Ok(bytes) if !bytes.is_empty() => Ok(Some(bytes)),
        Ok(_) => Err(ApiError::bad_request(
            "Decoded Ollama chat media payload cannot be empty",
        )),
        Err(err) => Err(ApiError::bad_request(format!(
            "Invalid base64 in Ollama chat media payload: {err}"
        ))),
    }
}

struct OllamaInlineMedia {
    images: Vec<Option<Vec<u8>>>,
    audios: Vec<Option<Vec<u8>>>,
    videos: Vec<Option<Vec<u8>>>,
}

fn collect_ollama_inline_media(
    messages: &[IncomingChatMessage],
) -> Result<OllamaInlineMedia, ApiError> {
    let (mut images, mut audios, mut videos) = (Vec::new(), Vec::new(), Vec::new());
    for msg in messages {
        if let Some(IncomingMessageContent::Parts(parts)) = &msg.content {
            for part in parts {
                match part {
                    IncomingContentPart::ImageUrl { image_url } => {
                        images.push(decode_ollama_inline_media_bytes(&image_url.url)?);
                    }
                    IncomingContentPart::AudioUrl { audio_url } => {
                        audios.push(decode_ollama_inline_media_bytes(&audio_url.url)?);
                    }
                    IncomingContentPart::InputAudio { input_audio } => {
                        audios.push(decode_ollama_inline_media_bytes(&input_audio.data)?);
                    }
                    IncomingContentPart::VideoUrl { video_url } => {
                        videos.push(decode_ollama_inline_media_bytes(&video_url.url)?);
                    }
                    IncomingContentPart::Text { .. }
                    | IncomingContentPart::Refusal { .. }
                    | IncomingContentPart::File { .. } => {}
                }
            }
        }
        if let Some(raw_images) = &msg.images {
            for raw in raw_images {
                images.push(decode_ollama_inline_media_bytes(raw)?);
            }
        }
    }
    Ok(OllamaInlineMedia {
        images,
        audios,
        videos,
    })
}

async fn resolve_ollama_chat_backend(
    state: &Arc<AppState>,
    requested_model: Option<&str>,
    is_alias: bool,
) -> Result<Arc<dyn InferenceBackend>, ApiError> {
    let hosted = state.backend.hosted_model_entries();
    if is_alias || hosted.len() <= 1 {
        let current_model = state.backend.model_name();
        if !is_alias && !check_model_match(requested_model, current_model) {
            return Err(ApiError::not_found(format!(
                "{}: '{}'",
                names::MSG_MODEL_NOT_FOUND,
                requested_model.unwrap_or("")
            )));
        }
        return Ok(Arc::clone(&state.backend));
    }
    let matched_id = match requested_model.map(str::trim).filter(|m| !m.is_empty()) {
        None => None,
        Some(req_m) => {
            let found = hosted
                .iter()
                .find(|entry| check_model_match(Some(req_m), &entry.id))
                .map(|entry| entry.id.clone());
            match found {
                Some(id) => Some(id),
                None => {
                    return Err(ApiError::not_found(format!(
                        "{}: '{req_m}'",
                        names::MSG_MODEL_NOT_FOUND
                    )));
                }
            }
        }
    };
    let state_for_switch = Arc::clone(state);
    tokio::task::spawn_blocking(move || {
        state_for_switch.resolve_backend_for_model(matched_id.as_deref())
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("Multi-model Ollama chat switch failed: {join_err}"),
            names::ERROR_TYPE_SERVER,
        )
    })?
}

fn lower_ollama_chat_prompt(
    backend: &dyn InferenceBackend,
    raw_messages: &[IncomingChatMessage],
    chat_messages: &[flm_tokenizer::chat_template::ChatMessage],
    template: &flm_tokenizer::chat_template::ChatTemplate,
    tool_specs: &[ToolSpec],
) -> Result<(String, flm_tokenizer::PromptPlan, usize), ApiError> {
    let prompt = template
        .render_with_tools(chat_messages, tool_specs, true)
        .map_err(|e| {
            ApiError::internal(
                format!("Chat template rendering failed: {e}"),
                names::ERROR_TYPE_TEMPLATE,
            )
        })?;
    if chat_messages
        .iter()
        .any(flm_tokenizer::chat_template::ChatMessage::has_media)
    {
        let inline = collect_ollama_inline_media(raw_messages)?;
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_media_parts_with_sentinels(
                chat_messages,
                &inline.images,
                &inline.audios,
                &inline.videos,
            );
        let sentinel_prompt = template
            .render_with_tools(&sentinel_messages, tool_specs, true)
            .map_err(|e| {
                ApiError::internal(
                    format!("Chat template sentinel rendering failed: {e}"),
                    names::ERROR_TYPE_TEMPLATE,
                )
            })?;
        let plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend(
            backend,
            &sentinel_prompt,
            &attachments,
        )
        .map_err(|e| {
            ApiError::internal(
                format!("Prompt tokenization failed: {e}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?;
        let token_len = plan.len();
        return Ok((prompt, plan, token_len));
    }
    let prompt_tokens = backend.encode(&prompt, true).map_err(|e| {
        ApiError::internal(
            format!("Prompt tokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let token_len = prompt_tokens.len();
    Ok((
        prompt,
        flm_tokenizer::PromptPlan::from_tokens(prompt_tokens),
        token_len,
    ))
}

/// Handle `POST /api/chat` request (streaming NDJSON or non-streaming JSON).
///
/// # Errors
/// Returns [`ApiError`] if model is unknown, messages are empty without `keep_alive`, or generation fails.
pub async fn handle_chat(
    State(state): State<Arc<AppState>>,
    auth_ext: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(request): Json<OllamaChatRequest>,
) -> Result<Response, ApiError> {
    let start_instant = Instant::now();
    if state.is_shutting_down() {
        return Err(ApiError::internal(
            names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            names::ERROR_TYPE_SERVER,
        ));
    }

    let is_alias = request.model.as_deref().is_some_and(|m| {
        crate::api::ollama::lifecycle::find_ollama_alias_for_state(&state, m).is_some()
    });
    let auth_key = resolve_authenticated_ollama_key(&state, auth_ext.as_ref());
    if let Some(ref named_key) = auth_key {
        enforce_ollama_model_policy(
            named_key,
            request.model.as_deref(),
            state.backend.model_name(),
            is_alias,
        )?;
    }
    let active_backend =
        resolve_ollama_chat_backend(&state, request.model.as_deref(), is_alias).await?;

    if request.messages.is_empty() {
        if let Some(ref ka) = request.keep_alive {
            return Ok(build_empty_messages_keep_alive_response(
                &state,
                active_backend.model_name(),
                ka,
            ));
        }
        return Err(ApiError::bad_request(names::MSG_EMPTY_MESSAGES));
    }
    crate::api::ollama::lifecycle::mark_ollama_model_loaded_for_state(&state);

    let think_budget = request
        .think
        .as_ref()
        .and_then(OllamaThinkValue::budget_tokens);
    let think_enabled = request
        .think
        .as_ref()
        .is_some_and(OllamaThinkValue::is_enabled);
    if think_budget.is_some() || think_enabled {
        crate::api::reasoning_budget::validate_thinking_channel_if_budget_requested(
            think_budget.or(Some(0)),
            active_backend.as_ref(),
        )?;
    }

    let last_has_open_think = request
        .messages
        .last()
        .and_then(IncomingChatMessage::text)
        .is_some_and(|t| t.trim_end().ends_with(OPEN_THINK_SUFFIX));
    let thinking_option = if think_enabled || last_has_open_think {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };

    let tool_specs = convert_ollama_tools(request.tools.as_deref());
    let chat_messages = parse_incoming_roles(&request.messages);
    let template =
        chat_template_for(active_backend.as_ref(), thinking_option)?.with_tools(tool_specs.clone());
    let prompt_start = Instant::now();
    let (prompt, prompt_plan, prompt_token_count) = lower_ollama_chat_prompt(
        active_backend.as_ref(),
        &request.messages,
        &chat_messages,
        &template,
        &tool_specs,
    )?;
    let prompt_eval_dur_nanos = duration_as_nanos_u64(prompt_start.elapsed());

    let mut params = build_gen_params_for_backend(
        request.options.as_ref(),
        &state,
        active_backend.as_ref(),
        prompt,
        prompt_token_count,
        prompt_eval_dur_nanos,
    )?;
    params.prompt_plan = Some(prompt_plan);
    params.resolved_backend = Some(active_backend);
    if let Some(ref named_key) = auth_key
        && let Some(token_cap) = named_key.quota.max_tokens_per_request
    {
        params.max_tokens = params.max_tokens.min(token_cap);
        params.cfg.max_new_tokens = Some(params.max_tokens);
    }
    let budget_reservation = match auth_key.as_ref() {
        Some(named_key) => Some(
            state
                .quota_tracker
                .reserve_budget(named_key, params.prompt_tokens, params.max_tokens)
                .map_err(crate::quota::QuotaViolation::into_api_error)?,
        ),
        None => None,
    };
    params.think = !matches!(request.think, Some(OllamaThinkValue::Bool(false)));
    params.reasoning_budget = think_budget;
    params.tools = tool_specs;
    params.keep_alive = request.keep_alive;
    if request.lora.is_some() {
        params.lora = request.lora;
    }
    crate::api::lora::validate_request_lora_adapters(&state.lora_manager, params.lora.as_deref())?;
    let is_stream = !matches!(request.stream, Some(false));

    if is_stream {
        Ok(stream_ollama_chat(
            state,
            params,
            start_instant,
            budget_reservation,
        ))
    } else {
        handle_non_stream_ollama_chat(state, params, start_instant, budget_reservation).await
    }
}

fn execute_non_stream_chat(
    state: &Arc<AppState>,
    params: &OllamaGenParams,
) -> Result<(String, usize, u64, u64), ApiError> {
    let req_guard = crate::state::RequestGuard::new(
        Arc::clone(state),
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let lock_start = Instant::now();
    let guard = state.acquire_inference_lock();
    state.track_prompt_tokens(params.prompt_tokens);
    let load_duration_nanos = duration_as_nanos_u64(lock_start.elapsed());
    let gen_start = Instant::now();
    let mut generated_count = 0usize;
    let mut text = String::new();
    let mut stopped_on_stop_seq = false;
    let max_stop_bytes = params.stop.iter().fold(0usize, |acc, s| acc.max(s.len()));

    let active_backend = params
        .resolved_backend
        .as_deref()
        .unwrap_or_else(|| state.backend.as_ref());
    let thinking_dfa = if crate::api::reasoning_budget::model_has_thinking_channel(active_backend) {
        Some(
            crate::api::reasoning_budget::build_thinking_dfa_for_generation(
                params.reasoning_budget,
                active_backend,
            ),
        )
    } else {
        None
    };

    let gen_res = crate::api::reasoning_budget::with_active_thinking_dfa(thinking_dfa, || {
        crate::inference::with_active_lora_context(
            &state.lora_manager,
            params.lora.as_deref(),
            || {
                crate::inference::with_active_sampling_params(&params.sampling_params, || {
                    let mut on_token = |token_str: &str, token_id: u32| {
                        if state.is_shutting_down() || token_id == u32::MAX {
                            return Ok(false);
                        }
                        generated_count = generated_count.saturating_add(1);
                        let piece_bytes = token_str.len();
                        text.push_str(token_str);

                        if max_stop_bytes > 0 {
                            let lookback_start = text.floor_char_boundary(
                                text.len()
                                    .saturating_sub(max_stop_bytes.saturating_add(piece_bytes)),
                            );
                            let tail = text.get(lookback_start..).unwrap_or("");
                            if let Some((rel_pos, _matched)) =
                                crate::api::stop_holdback::find_earliest_stop_match(
                                    tail,
                                    &params.stop,
                                )
                            {
                                text.truncate(lookback_start.saturating_add(rel_pos));
                                stopped_on_stop_seq = true;
                                return Ok(false);
                            }
                        }

                        Ok(generated_count < params.max_tokens)
                    };
                    if let Some(ref prompt_plan) = params.prompt_plan {
                        active_backend.generate_stream_with_plan(
                            &params.prompt,
                            &crate::backend::StreamGenerationOptions {
                                prompt_plan,
                                config: Some(&params.cfg),
                                max_tokens: Some(params.max_tokens),
                                seed: params.seed,
                                greedy: params.greedy,
                                tools: &[],
                                tool_choice: None,
                                session_id: None,
                            },
                            &mut on_token,
                        )
                    } else {
                        active_backend.generate_stream(
                            &params.prompt,
                            Some(&params.cfg),
                            Some(params.max_tokens),
                            params.seed,
                            params.greedy,
                            &mut on_token,
                        )
                    }
                })
            },
        )
    });

    let generated_text = match gen_res {
        Ok(full_text) => {
            if stopped_on_stop_seq || (!text.is_empty() && text.len() < full_text.len()) {
                text
            } else {
                full_text
            }
        }
        Err(e) => {
            tracing::error!("Text generation failed: {e}");
            return Err(ApiError::internal(
                format!("Text generation failed: {e}"),
                names::ERROR_TYPE_INFERENCE,
            ));
        }
    };

    state.track_completion_tokens(generated_count);
    let eval_duration_nanos = duration_as_nanos_u64(gen_start.elapsed());
    drop(guard);
    drop(req_guard);
    Ok((
        generated_text,
        generated_count,
        load_duration_nanos,
        eval_duration_nanos,
    ))
}

fn parse_non_stream_chat_output(
    params: &OllamaGenParams,
    raw_text: &str,
) -> (String, Option<String>, Option<Vec<OllamaToolCall>>) {
    let initial_thinking = infer_thinking_from_prompt(&params.prompt) == ThinkingOption::On;
    let mut parser = StreamingToolParser::new()
        .with_initial_thinking(initial_thinking)
        .with_dialect(params.parser_dialect)
        .with_tools(params.tools.clone());
    let mut events = parser.push(raw_text);
    events.extend(parser.finish());

    let mut content = String::new();
    let mut thinking = String::new();
    let mut tool_calls = Vec::new();
    let mut tool_names_by_id = std::collections::HashMap::new();
    for event in events {
        match event {
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::Reasoning(r) => thinking.push_str(&r),
            StreamEvent::ToolCall(tc) => {
                if let Some(ref name) = tc.name
                    && !name.is_empty()
                {
                    tool_names_by_id.insert(tc.id.clone(), name.clone());
                }
                if !tc.is_complete {
                    continue;
                }
                let idx = tool_calls.len();
                let args_val = if let Some(parsed) = tc.parsed_arguments {
                    parsed
                } else {
                    let args_raw = if tc.arguments_buffer.is_empty() {
                        &tc.arguments_delta
                    } else {
                        &tc.arguments_buffer
                    };
                    match serde_json::from_str::<serde_json::Value>(args_raw) {
                        Ok(val) => val,
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                tool_id = %tc.id,
                                "Falling back to empty JSON object for unparseable non-stream Ollama tool arguments"
                            );
                            serde_json::Value::Object(serde_json::Map::new())
                        }
                    }
                };
                let resolved_name = tc
                    .name
                    .as_deref()
                    .or_else(|| tool_names_by_id.get(&tc.id).map(String::as_str))
                    .unwrap_or("")
                    .to_owned();
                tool_calls.push(OllamaToolCall {
                    id: Some(tc.id.to_string()),
                    call_type: Some(TOOL_CALL_TYPE_FUNCTION.to_owned()),
                    function: OllamaToolCallFunction {
                        index: Some(idx),
                        name: resolved_name,
                        arguments: args_val,
                    },
                });
            }
        }
    }
    let thinking_opt = if !thinking.is_empty() && (params.think || initial_thinking) {
        Some(thinking)
    } else {
        None
    };
    let tools_opt = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };
    (content, thinking_opt, tools_opt)
}

async fn handle_non_stream_ollama_chat(
    state: Arc<AppState>,
    params: OllamaGenParams,
    start_instant: Instant,
    mut budget_reservation: Option<crate::quota::TokenBudgetReservation>,
) -> Result<Response, ApiError> {
    let (text, count, load_nanos, eval_nanos) = {
        let (state_ref, params_ref) = (Arc::clone(&state), params.clone());
        tokio::task::spawn_blocking(move || execute_non_stream_chat(&state_ref, &params_ref))
            .await
            .map_err(|e| {
                ApiError::internal(
                    format!("Inference task failed: {e}"),
                    names::ERROR_TYPE_SERVER,
                )
            })??
    };

    if let Some(ref mut reservation) = budget_reservation {
        let total_u64 = (params.prompt_tokens.saturating_add(count)) as u64;
        let usage = reservation.commit_actual(total_u64);
        tracing::trace!(
            total_tokens = usage.total_tokens_used,
            "committed Ollama non-stream token budget"
        );
    }

    crate::api::ollama::lifecycle::apply_ollama_keep_alive_for_state(
        &state,
        params.keep_alive.as_ref(),
    );

    let total_nanos = duration_as_nanos_u64(start_instant.elapsed());
    let (cleaned_text, thinking_opt, tool_calls_opt) = parse_non_stream_chat_output(&params, &text);
    let done_reason = if count >= params.max_tokens {
        names::FINISH_REASON_LENGTH
    } else {
        names::FINISH_REASON_STOP
    };

    let response = OllamaChatResponse {
        model: params.chosen_model,
        created_at: format_iso8601(SystemTime::now()),
        message: OllamaChatMessage {
            role: names::ROLE_ASSISTANT.to_owned(),
            content: cleaned_text,
            thinking: thinking_opt,
            images: None,
            tool_calls: tool_calls_opt,
        },
        done_reason: Some(done_reason.to_owned()),
        done: true,
        total_duration: Some(total_nanos),
        load_duration: Some(load_nanos),
        prompt_eval_count: Some(params.prompt_tokens),
        prompt_eval_duration: Some(params.prompt_eval_duration),
        eval_count: Some(count),
        eval_duration: Some(eval_nanos),
    };

    Ok(Json(response).into_response())
}

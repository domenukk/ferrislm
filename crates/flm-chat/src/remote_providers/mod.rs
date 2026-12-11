#![forbid(unsafe_code)]
//! First-class Cloud & Local API provider protocols (`GeminiNative`, `AnthropicMessages`, & `OpenAiCompatible`)
//! for [`crate::RemoteHttpBackend`].

use std::collections::{BTreeMap, HashMap, VecDeque};

pub use flm_agent::sdk::{GEMINI_V1BETA_BASE_URL, OPENAI_CHAT_COMPLETIONS_URL};
use flm_agent::{
    GenerateRequest,
    backend::TokenEvent,
    sdk::remote_wire::{MIME_APPLICATION_PDF, ParsedMediaSegment},
    types::{AnthropicReasoningBlock, GeminiCallThoughtSignature, ProviderReasoningMeta},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::remote_transport::{
    ParsedSseDelta, RemoteHttpRequest, SSE_DONE_MARKER, SseFrame, parse_sse_frame_delta,
    stream_frame::format_tool_call_tag_block,
};

/// Canonical Gemini `OpenAI`-compatible chat completions endpoint.
pub const GEMINI_OPENAI_CHAT_URL: &str =
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";

/// Canonical `OpenRouter` chat completions endpoint.
pub const OPENROUTER_CHAT_COMPLETIONS_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

const HEADER_X_GOOG_API_KEY: &str = "x-goog-api-key";
const SHORTHAND_AUTO: &str = "auto";
const SHORTHAND_GEMINI: &str = "gemini";
const SHORTHAND_ANTHROPIC: &str = "anthropic";
const GEMINI_SSE_QUERY_KEY: &str = "alt";
const GEMINI_SSE_QUERY_VAL: &str = "sse";
const GEMINI_GENERATE_CONTENT_SUFFIX: &str = ":generatecontent";
const GEMINI_STREAM_GENERATE_CONTENT_SUFFIX: &str = ":streamGenerateContent";

pub mod anthropic;
mod gemini;
#[cfg(not(target_arch = "wasm32"))]
pub mod model_probe;
mod openai;
pub mod server_batch;
#[cfg(not(target_arch = "wasm32"))]
mod slash_commands;
pub mod url_parse;
mod wire;

pub use anthropic::{
    ANTHROPIC_API_KEY_HEADER, ANTHROPIC_API_VERSION_2023_06_01, ANTHROPIC_API_VERSION_HEADER,
    ANTHROPIC_MESSAGES_URL, DEFAULT_ANTHROPIC_MAX_TOKENS, MIN_ANTHROPIC_THINKING_BUDGET_TOKENS,
    MidStreamSseError, build_anthropic_messages_body, build_anthropic_messages_body_with_context,
    extract_mid_stream_sse_error, resolve_anthropic_messages_url,
};
pub use gemini::{
    build_gemini_native_body, build_gemini_native_body_for_model,
    build_gemini_native_body_with_context,
};
#[cfg(not(target_arch = "wasm32"))]
pub use model_probe::{
    MODEL_PROBE_TIMEOUT_MS, ProbedRemoteModelCapabilities, parse_provider_model_metadata_json,
    probe_remote_model_capabilities,
};
pub use openai::{
    build_openai_compatible_body, build_openai_compatible_body_with_context, is_flm_serve_endpoint,
};
pub use server_batch::{
    CoalescedServerDispatchPlan, HEADER_FLM_COALESCED_BATCH_SIZE, HEADER_FLM_PREFIX_GROUP,
    HEADER_FLM_PREFIX_ROLE, HEADER_FLM_SHARED_PREFIX_MESSAGES, OutboundServerRequestItem,
    ServerEndpointGroupKey, ServerPrefillRole, plan_server_batch_coalescing,
};
pub use url_parse::{
    ANTHROPIC_API_HOST, EndpointScheme, EndpointUrlParseError, GEMINI_API_HOST,
    GEMINI_V1BETA_PATH_SUFFIX, ParsedEndpointUrl, parse_endpoint_url,
};
use wire::empty_json_object;

pub use crate::turn::schema_sanitize::{
    DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, DEFAULT_GOVERNOR_REMAINING_TOKENS, ProviderSchemaTarget,
    STOP_SEQ_THINK_END, STOP_SEQ_TOOL_CALL_END, THINKING_BUDGET_TOOL_HEADROOM_TOKENS,
    compute_clamped_thinking_budget, dynamic_stop_sequences_for_model,
    dynamic_stop_sequences_for_style, provider_stop_sequences, sanitize_schema_for_provider,
};

const fn is_shorthand_provider_selector(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(SHORTHAND_AUTO)
        || trimmed.eq_ignore_ascii_case(SHORTHAND_GEMINI)
        || trimmed.eq_ignore_ascii_case(SHORTHAND_ANTHROPIC)
}

fn has_gemini_api_key_prefix(api_key: Option<&str>) -> bool {
    api_key
        .map(str::trim)
        .is_some_and(|k| k.starts_with("AQ.") || k.starts_with("AIza"))
}

fn has_anthropic_api_key_prefix(api_key: Option<&str>) -> bool {
    api_key
        .map(str::trim)
        .is_some_and(|k| k.starts_with("sk-ant-"))
}

/// Wire protocol spoken by a [`crate::remote_transport::RemoteHttpBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiProviderProtocol {
    /// Automatically detects `GeminiNative`, `AnthropicMessages`, or `OpenAiCompatible` from endpoint URL and API key format.
    #[default]
    Auto,
    /// Google Gemini Native REST/SSE (`:streamGenerateContent?alt=sse`).
    GeminiNative,
    /// `OpenAI` `/v1/chat/completions` SSE protocol (`OpenAI`, Gemini `/v1beta/openai`, `OpenRouter`, Groq, `DeepSeek`, vLLM, `flm-serve`).
    OpenAiCompatible,
    /// Anthropic `/v1/messages` SSE protocol (`x-api-key`, `anthropic-version: 2023-06-01`, `content_block_delta`).
    AnthropicMessages,
}

impl ApiProviderProtocol {
    /// Resolves `Auto` into a concrete protocol (`GeminiNative`, `AnthropicMessages`, or `OpenAiCompatible`).
    #[must_use]
    pub fn resolve(self, endpoint_url: &str, api_key: Option<&str>) -> Self {
        match self {
            Self::GeminiNative => Self::GeminiNative,
            Self::OpenAiCompatible => Self::OpenAiCompatible,
            Self::AnthropicMessages => Self::AnthropicMessages,
            Self::Auto => {
                let trimmed = endpoint_url.trim();
                if trimmed.eq_ignore_ascii_case(SHORTHAND_ANTHROPIC) {
                    return Self::AnthropicMessages;
                }
                if trimmed.eq_ignore_ascii_case(SHORTHAND_GEMINI) {
                    return Self::GeminiNative;
                }
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(SHORTHAND_AUTO) {
                    return if has_anthropic_api_key_prefix(api_key) {
                        Self::AnthropicMessages
                    } else if has_gemini_api_key_prefix(api_key) {
                        Self::GeminiNative
                    } else {
                        Self::OpenAiCompatible
                    };
                }
                let Ok(parsed) = parse_endpoint_url(trimmed) else {
                    return Self::OpenAiCompatible;
                };
                let path_lower = parsed.normalized_path().to_ascii_lowercase();
                if path_lower.ends_with("/v1/messages") || path_lower.ends_with("/messages") {
                    Self::AnthropicMessages
                } else if path_lower.ends_with("/chat/completions")
                    || path_lower.ends_with("/openai")
                    || path_lower.contains("/openai/")
                {
                    Self::OpenAiCompatible
                } else if parsed.is_anthropic_api_host() {
                    Self::AnthropicMessages
                } else if path_lower.contains(":streamgeneratecontent")
                    || path_lower.contains(":generatecontent")
                    || parsed.is_gemini_api_host()
                {
                    Self::GeminiNative
                } else {
                    Self::OpenAiCompatible
                }
            }
        }
    }
}

/// Builds the full [`RemoteHttpRequest`] (URL, headers, and JSON body) for `req` using `protocol`.
///
/// # Errors
/// Returns an error string if the endpoint URL is malformed or serializing the request body fails.
pub fn build_provider_http_request(
    protocol: ApiProviderProtocol,
    endpoint_url: &str,
    model_id: &str,
    api_key: Option<&str>,
    req: &GenerateRequest,
) -> Result<(ApiProviderProtocol, RemoteHttpRequest), String> {
    build_provider_http_request_with_mode(protocol, endpoint_url, model_id, api_key, req, None)
}

/// Builds the full [`RemoteHttpRequest`] with an optional explicit `flm-serve` mode override.
///
/// # Errors
/// Returns an error string if the endpoint URL is malformed or serializing the request body fails.
pub fn build_provider_http_request_with_mode(
    protocol: ApiProviderProtocol,
    endpoint_url: &str,
    model_id: &str,
    api_key: Option<&str>,
    req: &GenerateRequest,
    explicit_flm_serve: Option<bool>,
) -> Result<(ApiProviderProtocol, RemoteHttpRequest), String> {
    let trimmed_endpoint = endpoint_url.trim();
    if !is_shorthand_provider_selector(trimmed_endpoint) {
        parse_endpoint_url(trimmed_endpoint).map_err(|err| err.to_string())?;
    }

    let effective = protocol.resolve(endpoint_url, api_key);
    let (resolved_protocol, url, body_json, is_flm_serve) = match effective {
        ApiProviderProtocol::GeminiNative => {
            let resolved_url = resolve_gemini_native_sse_url(endpoint_url, model_id);
            let body = build_gemini_native_body_for_model(
                model_id,
                req,
                DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS,
            )?;
            (ApiProviderProtocol::GeminiNative, resolved_url, body, false)
        }
        ApiProviderProtocol::AnthropicMessages => {
            let resolved_url = resolve_anthropic_messages_url(endpoint_url);
            let body = build_anthropic_messages_body(model_id, req)?;
            (
                ApiProviderProtocol::AnthropicMessages,
                resolved_url,
                body,
                false,
            )
        }
        ApiProviderProtocol::OpenAiCompatible | ApiProviderProtocol::Auto => {
            let resolved_url = resolve_openai_compatible_url(endpoint_url, api_key);
            let target = crate::turn::schema_sanitize::resolve_provider_schema_target(
                ApiProviderProtocol::OpenAiCompatible,
                &resolved_url,
                model_id,
            );
            let flm_serve = is_flm_serve_endpoint(
                ApiProviderProtocol::OpenAiCompatible,
                &resolved_url,
                model_id,
                explicit_flm_serve,
            );
            let body = openai::build_openai_compatible_body_for_target(
                model_id,
                req,
                target,
                DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS,
                flm_serve,
            )?;
            (
                ApiProviderProtocol::OpenAiCompatible,
                resolved_url,
                body,
                flm_serve,
            )
        }
    };

    if url.is_empty() {
        return Err(format!("invalid provider endpoint URL '{endpoint_url}'"));
    }

    let mut headers = HashMap::new();
    if is_flm_serve
        && let Some(ref sid) = req.session_id
        && let Some(clean_sid) =
            crate::remote_transport::sanitize_flm_session_header_id(sid.as_str())
    {
        headers.insert(
            crate::remote_transport::HEADER_FLM_SESSION.to_owned(),
            clean_sid,
        );
    }

    let is_exact_gemini_target = parse_endpoint_url(&url).is_ok_and(|u| u.is_gemini_api_host());
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        if resolved_protocol == ApiProviderProtocol::AnthropicMessages {
            headers.insert(ANTHROPIC_API_KEY_HEADER.to_owned(), key.to_owned());
            headers.insert(
                ANTHROPIC_API_VERSION_HEADER.to_owned(),
                ANTHROPIC_API_VERSION_2023_06_01.to_owned(),
            );
        } else if resolved_protocol == ApiProviderProtocol::GeminiNative || is_exact_gemini_target {
            headers.insert(HEADER_X_GOOG_API_KEY.to_owned(), key.to_owned());
        }
    } else if resolved_protocol == ApiProviderProtocol::AnthropicMessages {
        headers.insert(
            ANTHROPIC_API_VERSION_HEADER.to_owned(),
            ANTHROPIC_API_VERSION_2023_06_01.to_owned(),
        );
    }

    Ok((
        resolved_protocol,
        RemoteHttpRequest {
            url,
            model_id: model_id.to_owned(),
            api_key: api_key.map(ToOwned::to_owned),
            headers,
            body_json,
        },
    ))
}

/// Normalizes a bare Google Gemini API origin to include `/v1beta`, preserving `?query` and `#fragment`.
#[must_use]
pub fn normalize_gemini_base_url(endpoint_url: &str) -> String {
    let Ok(parsed) = parse_endpoint_url(endpoint_url) else {
        return String::new();
    };
    let clean_path = parsed.normalized_path();
    let target_path = if parsed.is_gemini_api_host() && clean_path.is_empty() {
        GEMINI_V1BETA_PATH_SUFFIX
    } else {
        clean_path.as_str()
    };
    parsed.format_with_path(target_path)
}

fn strip_suffix_ignore_ascii_case<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let start = s.len().checked_sub(suffix.len())?;
    if s.get(start..)?.eq_ignore_ascii_case(suffix) {
        s.get(..start)
    } else {
        None
    }
}

/// Resolves the SSE streaming URL (`:streamGenerateContent?alt=sse`) for a Gemini Native endpoint.
#[must_use]
pub fn resolve_gemini_native_sse_url(endpoint_url: &str, model_id: &str) -> String {
    let trimmed = endpoint_url.trim();
    let clean_model = model_id.trim().trim_start_matches("models/");
    if clean_model.is_empty()
        || clean_model.contains("..")
        || clean_model
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '?' | '#' | '%' | '@' | '\r' | '\n' | '\0'))
    {
        return String::new();
    }
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(SHORTHAND_AUTO)
        || trimmed.eq_ignore_ascii_case(SHORTHAND_GEMINI)
    {
        return format!(
            "{GEMINI_V1BETA_BASE_URL}/models/{clean_model}{GEMINI_STREAM_GENERATE_CONTENT_SUFFIX}?alt=sse"
        );
    }
    let Ok(parsed) = parse_endpoint_url(trimmed) else {
        return String::new();
    };
    let clean_path = parsed.normalized_path();
    let base_path = if parsed.is_gemini_api_host() && clean_path.is_empty() {
        GEMINI_V1BETA_PATH_SUFFIX
    } else {
        clean_path.as_str()
    };
    let target_path = if let Some(prefix) =
        strip_suffix_ignore_ascii_case(base_path, GEMINI_STREAM_GENERATE_CONTENT_SUFFIX)
    {
        format!("{prefix}{GEMINI_STREAM_GENERATE_CONTENT_SUFFIX}")
    } else if let Some(prefix) =
        strip_suffix_ignore_ascii_case(base_path, GEMINI_GENERATE_CONTENT_SUFFIX)
    {
        format!("{prefix}{GEMINI_STREAM_GENERATE_CONTENT_SUFFIX}")
    } else if let Some(prefix) = strip_suffix_ignore_ascii_case(base_path, "/models") {
        format!("{prefix}/models/{clean_model}{GEMINI_STREAM_GENERATE_CONTENT_SUFFIX}")
    } else {
        format!("{base_path}/models/{clean_model}{GEMINI_STREAM_GENERATE_CONTENT_SUFFIX}")
    };
    let merged_query =
        url_parse::merge_query_parameter(parsed.query, GEMINI_SSE_QUERY_KEY, GEMINI_SSE_QUERY_VAL);
    parsed.format_with_parts(&target_path, Some(&merged_query), parsed.fragment)
}

/// Resolves the target `/chat/completions` URL for an `OpenAI`-compatible endpoint.
#[must_use]
pub fn resolve_openai_compatible_url(endpoint_url: &str, api_key: Option<&str>) -> String {
    let trimmed = endpoint_url.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(SHORTHAND_AUTO) {
        if has_gemini_api_key_prefix(api_key) {
            return GEMINI_OPENAI_CHAT_URL.to_owned();
        }
        return OPENAI_CHAT_COMPLETIONS_URL.to_owned();
    }
    let Ok(parsed) = parse_endpoint_url(trimmed) else {
        return String::new();
    };
    let clean_path = parsed.normalized_path();
    let target_path = if clean_path.ends_with("/chat/completions") {
        clean_path
    } else if clean_path.ends_with("/v1") || clean_path.ends_with("/openai") {
        format!("{clean_path}/chat/completions")
    } else {
        format!("{clean_path}/v1/chat/completions")
    };
    parsed.format_with_path(&target_path)
}

/// Normalizes a remote inference endpoint URL according to its auto-detected provider protocol.
#[must_use]
pub fn normalize_remote_endpoint_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() || parse_endpoint_url(trimmed).is_err() {
        return String::new();
    }
    match ApiProviderProtocol::Auto.resolve(trimmed, None) {
        ApiProviderProtocol::GeminiNative => normalize_gemini_base_url(trimmed),
        ApiProviderProtocol::AnthropicMessages => resolve_anthropic_messages_url(trimmed),
        ApiProviderProtocol::OpenAiCompatible | ApiProviderProtocol::Auto => {
            resolve_openai_compatible_url(trimmed, None)
        }
    }
}

pub(crate) fn strip_hydrated_pdf_attachment_xml(segments: &mut Vec<ParsedMediaSegment>) {
    const XML_CLOSE: &str = "</attachment>";
    let pdf_names: Vec<String> = segments
        .iter()
        .filter_map(|seg| match seg {
            ParsedMediaSegment::Media {
                filename: Some(name),
                mime_type,
                ..
            } if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) => Some(name.clone()),
            _ => None,
        })
        .collect();
    if pdf_names.is_empty() {
        return;
    }
    for seg in segments.iter_mut() {
        if let ParsedMediaSegment::Text(txt) = seg {
            for name in &pdf_names {
                let open_prefix =
                    format!("<attachment name=\"{name}\" mime=\"{MIME_APPLICATION_PDF}\">");
                while let Some(start_idx) = txt.find(&open_prefix) {
                    if let Some(rel_end) = txt
                        .get(start_idx + open_prefix.len()..)
                        .and_then(|s| s.find(XML_CLOSE))
                    {
                        let end_idx = start_idx + open_prefix.len() + rel_end + XML_CLOSE.len();
                        txt.drain(start_idx..end_idx);
                    } else {
                        break;
                    }
                }
            }
            let trimmed = txt.trim().to_owned();
            *txt = trimmed;
        }
    }
    segments.retain(|seg| !matches!(seg, ParsedMediaSegment::Text(t) if t.is_empty()));
}

pub(crate) fn parse_tool_arguments_json_object(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments) {
        Ok(val) if val.is_object() => val,
        Ok(_non_obj) => {
            tracing::debug!(
                "tool call arguments parsed as non-object JSON; defaulting to empty object"
            );
            empty_json_object()
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                "tool call arguments were not valid JSON; defaulting to empty object"
            );
            empty_json_object()
        }
    }
}

/// Stateful accumulator for provider SSE streams.
///
/// Extracts content, reasoning (`<think>`), provider signatures/redacted thinking, and tool calls
/// from `OpenAI` SSE streams (`delta.tool_calls`), Gemini Native SSE streams (`candidates[].content.parts[]`),
/// and Anthropic `/v1/messages` SSE streams (`content_block_delta`).
#[derive(Debug, Default)]
pub struct ProviderStreamAccumulator {
    tool_calls_by_index: BTreeMap<usize, (String, String, String)>,
    anthropic_reasoning_by_index: BTreeMap<usize, AnthropicReasoningBlock>,
    gemini_thought_signature: Option<String>,
    gemini_call_thought_signatures: Vec<GeminiCallThoughtSignature>,
    next_gemini_call_index: usize,
    last_error: Option<MidStreamSseError>,
    truncated_by_max_tokens: bool,
}

impl ProviderStreamAccumulator {
    /// Creates a new stream accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if there are uncommitted partial tool-call fragments.
    #[must_use]
    pub fn has_uncommitted_tool_calls(&self) -> bool {
        !self.tool_calls_by_index.is_empty()
    }

    /// Returns `true` if the stream signaled a token-limit cutoff (`max_tokens`, `length`, `MAX_TOKENS`).
    #[must_use]
    pub const fn truncated_by_max_tokens(&self) -> bool {
        self.truncated_by_max_tokens
    }

    /// Discards any uncommitted partial tool-call JSON fragments (e.g., before mid-stream resumption `L104.B.1`).
    pub fn discard_uncommitted_tool_calls(&mut self) {
        self.tool_calls_by_index.clear();
        self.truncated_by_max_tokens = false;
    }

    /// Takes the most recent structured [`MidStreamSseError`] detected by this accumulator, if any.
    pub const fn take_last_error(&mut self) -> Option<MidStreamSseError> {
        self.last_error.take()
    }

    /// Extracts any signed/redacted provider reasoning metadata captured during the stream.
    #[must_use]
    pub fn take_provider_reasoning_meta(&mut self) -> ProviderReasoningMeta {
        let mut meta = ProviderReasoningMeta {
            anthropic_reasoning_blocks: Vec::new(),
            anthropic_thinking_blocks: Vec::new(),
            anthropic_redacted_thinking: Vec::new(),
            gemini_thought_signature: self.gemini_thought_signature.take(),
            gemini_call_thought_signatures: std::mem::take(
                &mut self.gemini_call_thought_signatures,
            ),
        };
        for (_idx, blk) in std::mem::take(&mut self.anthropic_reasoning_by_index) {
            match blk {
                AnthropicReasoningBlock::Thinking {
                    thinking,
                    signature,
                } if !signature.is_empty() => {
                    meta.anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::Thinking {
                            thinking,
                            signature,
                        });
                }
                AnthropicReasoningBlock::RedactedThinking { data } if !data.is_empty() => {
                    meta.anthropic_reasoning_blocks
                        .push(AnthropicReasoningBlock::RedactedThinking { data });
                }
                _ => {}
            }
        }
        meta
    }

    fn try_process_gemini_candidates(
        &mut self,
        val: &Value,
        events: &mut VecDeque<TokenEvent>,
    ) -> bool {
        let Some(candidates) = val.get("candidates").and_then(Value::as_array) else {
            return false;
        };
        let mut saw_finish_reason = false;
        for cand in candidates {
            if let Some(reason) = cand
                .get("finishReason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|r| !r.is_empty())
            {
                saw_finish_reason = true;
                if reason.eq_ignore_ascii_case("max_tokens") {
                    self.truncated_by_max_tokens = true;
                }
            }
            let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for part in parts {
                let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
                let sig_opt = part
                    .get("thoughtSignature")
                    .or_else(|| part.get("thought_signature"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                if part.get("functionCall").is_none()
                    && let Some(ref sig) = sig_opt
                {
                    self.gemini_thought_signature = Some(sig.clone());
                }
                if let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    if is_thought {
                        events.push_back(TokenEvent::Reasoning(text.to_owned()));
                    } else {
                        events.push_back(TokenEvent::Content(text.to_owned()));
                    }
                }
                if let Some(fc) = part.get("functionCall")
                    && let Some(name) = fc.get("name").and_then(Value::as_str)
                {
                    let call_idx = self.next_gemini_call_index;
                    self.next_gemini_call_index = self.next_gemini_call_index.saturating_add(1);
                    let call_id_opt = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned);
                    if let Some(sig) = sig_opt {
                        self.gemini_call_thought_signatures
                            .push(GeminiCallThoughtSignature {
                                call_id: call_id_opt.clone(),
                                tool_name: name.to_owned(),
                                call_index: call_idx,
                                thought_signature: sig,
                            });
                    }
                    let args = fc.get("args").cloned().unwrap_or_else(empty_json_object);
                    self.tool_calls_by_index.insert(
                        call_idx,
                        (
                            call_id_opt.unwrap_or_else(String::new),
                            name.to_owned(),
                            args.to_string(),
                        ),
                    );
                }
            }
        }
        if saw_finish_reason {
            self.finish(events);
        }
        true
    }

    fn accumulate_openai_tool_calls_and_check_finish(&mut self, val: &Value) -> bool {
        let Some(choices) = val.get("choices").and_then(Value::as_array) else {
            return false;
        };
        if choices.iter().any(|c| {
            c.get("finish_reason")
                .and_then(Value::as_str)
                .is_some_and(|r| {
                    let trimmed = r.trim();
                    trimmed.eq_ignore_ascii_case("length")
                        || trimmed.eq_ignore_ascii_case("max_tokens")
                })
        }) {
            self.truncated_by_max_tokens = true;
        }
        let Some(first) = choices.first() else {
            return false;
        };
        if let Some(delta) = first.get("delta").or_else(|| first.get("message"))
            && let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array)
        {
            for (pos, tc) in tcs.iter().enumerate() {
                let idx = match tc.get("index").and_then(Value::as_u64).map(usize::try_from) {
                    Some(Ok(v)) => v,
                    Some(Err(err)) => {
                        tracing::debug!(error = %err, "tool_calls index integer overflow");
                        pos
                    }
                    None => pos,
                };
                let entry = self
                    .tool_calls_by_index
                    .entry(idx)
                    .or_insert_with(|| (String::new(), String::new(), String::new()));
                if let Some(id) = tc.get("id").and_then(Value::as_str)
                    && !id.is_empty()
                {
                    id.clone_into(&mut entry.0);
                }
                if let Some(func) = tc.get("function") {
                    if let Some(n) = func.get("name").and_then(Value::as_str) {
                        entry.1.push_str(n);
                    }
                    if let Some(a) = func.get("arguments").and_then(Value::as_str) {
                        entry.2.push_str(a);
                    }
                }
            }
        }
        first
            .get("finish_reason")
            .and_then(Value::as_str)
            .is_some_and(|r| {
                let trimmed = r.trim();
                matches!(trimmed, "tool_calls" | "stop")
                    || trimmed.eq_ignore_ascii_case("length")
                    || trimmed.eq_ignore_ascii_case("max_tokens")
            })
    }

    /// Processes a single [`SseFrame`] and appends any emitted [`TokenEvent`]s to `events`.
    pub fn process_frame(&mut self, frame: &SseFrame, events: &mut VecDeque<TokenEvent>) {
        if frame.is_done || frame.data.trim() == SSE_DONE_MARKER {
            self.finish(events);
            return;
        }
        if let Some(sse_err) = extract_mid_stream_sse_error(frame) {
            let msg = sse_err.format_diagnostic();
            self.last_error = Some(sse_err);
            events.push_back(TokenEvent::Error(msg));
            return;
        }
        let mut should_finish_openai = false;
        let trimmed = frame.data.trim();
        match serde_json::from_str::<Value>(trimmed) {
            Ok(val) => {
                if let Some(should_flush) = anthropic::try_process_anthropic_sse_value(
                    &val,
                    &mut self.tool_calls_by_index,
                    &mut self.anthropic_reasoning_by_index,
                    &mut self.truncated_by_max_tokens,
                    events,
                ) {
                    if should_flush {
                        self.finish(events);
                    }
                    return;
                }
                if self.try_process_gemini_candidates(&val, events) {
                    return;
                }
                should_finish_openai = self.accumulate_openai_tool_calls_and_check_finish(&val);
            }
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "SSE frame is not structured JSON; continuing to flat delta parser"
                );
            }
        }

        let delta: ParsedSseDelta = parse_sse_frame_delta(frame);
        if let Some(err) = delta.error {
            let msg = err.format_diagnostic();
            self.last_error = Some(err);
            events.push_back(TokenEvent::Error(msg));
            return;
        }
        if let Some(r) = delta.reasoning {
            events.push_back(TokenEvent::Reasoning(r));
        }
        if let Some(c) = delta.content {
            events.push_back(TokenEvent::Content(c));
        }
        if should_finish_openai {
            self.finish(events);
        }
    }

    /// Returns the most recently discovered buffered tool call name while streaming SSE
    /// `delta.tool_calls` / `tool_use` fragments before `finish()` emits `<tool_call>` blocks.
    #[must_use]
    pub fn active_buffering_tool_name(&self) -> Option<&str> {
        self.tool_calls_by_index
            .values()
            .rev()
            .find_map(|(_, name, _)| {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            })
    }

    /// Flushes any accumulated `OpenAI` `delta.tool_calls`, Gemini `functionCall`, or Anthropic
    /// `input_json_delta` tool calls as canonical `<tool_call>` blocks before `TokenEvent::Finish`.
    pub fn finish(&mut self, events: &mut VecDeque<TokenEvent>) {
        for (_, (id, name, arguments_json)) in std::mem::take(&mut self.tool_calls_by_index) {
            let trimmed_name = name.trim();
            if trimmed_name.is_empty() {
                continue;
            }
            let explicit_id = (!id.trim().is_empty()).then_some(id.as_str());
            let trimmed_args = arguments_json.trim();
            let valid_obj = if self.truncated_by_max_tokens {
                tracing::warn!(
                    tool = trimmed_name,
                    "SSE stream hit max_tokens limit; flagging buffered tool call malformed instead of empty object"
                );
                None
            } else if trimmed_args.is_empty() {
                Some(empty_json_object())
            } else {
                match serde_json::from_str::<Value>(trimmed_args) {
                    Ok(val) if val.is_object() => Some(val),
                    Ok(_non_obj) => {
                        tracing::warn!(
                            tool = trimmed_name,
                            "tool call arguments_json was non-object JSON; flagging malformed"
                        );
                        None
                    }
                    Err(err) => {
                        tracing::warn!(
                            tool = trimmed_name,
                            error = %err,
                            "tool call arguments_json was invalid JSON; flagging malformed instead of empty object"
                        );
                        None
                    }
                }
            };
            let block = match valid_obj {
                Some(ref parsed_args) => {
                    format_tool_call_tag_block(explicit_id, trimmed_name, parsed_args)
                }
                None => Some(flm_agent::sdk::remote_wire::format_malformed_tool_call_tag(
                    explicit_id,
                    trimmed_name,
                )),
            };
            if let Some(tag) = block {
                events.push_back(TokenEvent::Content(tag));
            }
        }
    }
}

#[cfg(test)]
mod tests;

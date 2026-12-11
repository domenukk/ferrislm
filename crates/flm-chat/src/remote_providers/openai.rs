#![forbid(unsafe_code)]
//! Spec-exact `OpenAI`, `OpenAI`-reasoning (`o1`/`o3`/`o4`/`gpt-5`), Groq, `OpenRouter`,
//! `DeepSeek`, and `flm-serve` `/v1/chat/completions` wire serializer.

use flm_agent::{
    ContentPart, GenerateRequest, Message, Role, ToolSpec,
    sdk::remote_wire::{
        MIME_APPLICATION_PDF, ParsedMediaKind, ParsedMediaSegment, is_openai_reasoning_model_slug,
        openai_audio_format_from_mime, parse_text_media_segments_with_resolver,
        strip_xml_tool_call_blocks, strip_xml_tool_response_wrapper,
    },
};

use super::{
    ApiProviderProtocol, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, DEFAULT_GOVERNOR_REMAINING_TOKENS,
    ProviderSchemaTarget, compute_clamped_thinking_budget, parse_endpoint_url,
    sanitize_schema_for_provider,
    wire::{
        OpenAiAssistantToolCall, OpenAiChatCompletionsRequest, OpenAiFilePayload,
        OpenAiImageUrlPayload, OpenAiInputAudioPayload, OpenAiToolCallFunction,
        OpenAiToolFunctionSpec, OpenAiToolKind, OpenAiToolSpec, OpenAiUserContent,
        OpenAiUserContentPart, OpenAiWireMessage,
    },
};
use crate::turn::schema_sanitize::provider_stop_sequences;

const CLOUD_MODEL_PREFIXES: &[&str] = &[
    "gpt-",
    "chatgpt-",
    "o1",
    "o3",
    "o4",
    "claude-",
    "gemini-",
    "grok-",
    "mistral-",
    "codestral",
    "pixtral",
    "ministral",
    "deepseek-",
    "command-r",
];

const CLOUD_PROVIDER_NAMESPACE_PREFIXES: &[&str] = &[
    "openai/",
    "anthropic/",
    "google/",
    "mistralai/",
    "deepseek/",
    "x-ai/",
    "meta-llama/",
    "groq/",
    "cohere/",
];

const FIRST_PARTY_FERRISLM_SLUGS: &[&str] = &[
    "flm-",
    "ferrislm",
    "edge0-8b",
    "edge0-9b",
    "edge0-10b",
    "edge0-32b",
    "edge0-35b",
    "edge0-tiny",
];

fn is_first_party_ferrislm_model_slug(model_id: &str) -> bool {
    let clean = flm_agent::sdk::strip_custom_model_prefix(model_id.trim());
    let bare = clean
        .rsplit('/')
        .next()
        .unwrap_or(clean)
        .trim()
        .to_ascii_lowercase();
    FIRST_PARTY_FERRISLM_SLUGS
        .iter()
        .any(|pfx| bare.starts_with(pfx))
}

fn is_known_cloud_model_slug(model_id: &str) -> bool {
    let lower = model_id.trim().to_ascii_lowercase();
    if CLOUD_PROVIDER_NAMESPACE_PREFIXES
        .iter()
        .any(|ns| lower.starts_with(ns))
    {
        return true;
    }
    let raw_bare = lower.rsplit('/').next().unwrap_or(lower.as_str());
    let bare = raw_bare.split(':').next().unwrap_or(raw_bare);
    CLOUD_MODEL_PREFIXES.iter().any(|pfx| {
        if *pfx == "o1" || *pfx == "o3" || *pfx == "o4" {
            bare == *pfx
                || bare
                    .strip_prefix(pfx)
                    .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('_'))
        } else {
            bare.starts_with(pfx)
        }
    })
}

/// Returns `true` when the target `(protocol, endpoint_url, model_id)` is an `flm-serve` endpoint
/// that accepts `enable_thinking`, `thinking_budget`, `prompt_cache_key`, `x-flm-*`, and `Last-Event-ID`.
#[must_use]
pub fn is_flm_serve_endpoint(
    protocol: ApiProviderProtocol,
    endpoint_url: &str,
    model_id: &str,
    explicit_flm_serve: Option<bool>,
) -> bool {
    if let Some(explicit) = explicit_flm_serve {
        return explicit;
    }
    if !matches!(
        protocol,
        ApiProviderProtocol::OpenAiCompatible | ApiProviderProtocol::Auto
    ) {
        return false;
    }
    if is_known_cloud_model_slug(model_id) {
        return false;
    }
    let trimmed = endpoint_url.trim();
    if !trimmed.is_empty() {
        let Ok(parsed) = parse_endpoint_url(trimmed) else {
            return false;
        };
        if parsed.is_gemini_api_host() || parsed.is_anthropic_api_host() {
            return false;
        }
    }
    is_first_party_ferrislm_model_slug(model_id)
}

/// Serializes a [`GenerateRequest`] into an `OpenAI`-compatible `/chat/completions` request body.
///
/// # Errors
/// Returns an error if serialization fails.
pub fn build_openai_compatible_body(
    model_id: &str,
    req: &GenerateRequest,
) -> Result<String, String> {
    build_openai_compatible_body_with_context(model_id, req, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS)
}

/// Serializes a [`GenerateRequest`] into an `OpenAI`-compatible `/chat/completions` request body
/// with an explicit `max_context` window for dynamic thinking budget governance (`L81.M`).
///
/// # Errors
/// Returns an error if serialization fails.
pub fn build_openai_compatible_body_with_context(
    model_id: &str,
    req: &GenerateRequest,
    max_context: usize,
) -> Result<String, String> {
    let target = crate::turn::schema_sanitize::resolve_provider_schema_target(
        ApiProviderProtocol::OpenAiCompatible,
        "",
        model_id,
    );
    let is_flm_serve =
        is_flm_serve_endpoint(ApiProviderProtocol::OpenAiCompatible, "", model_id, None);
    build_openai_compatible_body_for_target(model_id, req, target, max_context, is_flm_serve)
}

pub(super) fn build_openai_compatible_body_for_target(
    model_id: &str,
    req: &GenerateRequest,
    target: ProviderSchemaTarget,
    max_context: usize,
    is_flm_serve: bool,
) -> Result<String, String> {
    let model_lower = model_id.trim().to_ascii_lowercase();
    let include_reasoning_content = is_flm_serve || model_lower.contains("deepseek");
    let mut wire_messages = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        serialize_openai_message(m, include_reasoning_content, &mut wire_messages);
    }

    let prompt_cache_key = if is_flm_serve {
        req.session_id
            .as_ref()
            .map(|sid| sid.as_str().trim())
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let raw_max_tokens = req
        .max_tokens
        .map(flm_agent::TokenCount::get)
        .filter(|&m| m > 0);
    let is_reasoning_model = !is_flm_serve && is_openai_reasoning_model_slug(model_id);
    let (temperature, top_p, max_tokens, max_completion_tokens) = if is_reasoning_model {
        (None, None, None, raw_max_tokens)
    } else {
        (Some(req.temperature), Some(req.top_p), raw_max_tokens, None)
    };

    let (enable_thinking, thinking_budget) = if is_flm_serve {
        let remaining_tokens = req
            .max_tokens
            .map_or(DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t.get() as usize);
        let governed_budget = compute_clamped_thinking_budget(max_context, remaining_tokens);
        match req.enable_thinking {
            Some(think) => {
                let effective_think = think && governed_budget > 0;
                (
                    Some(effective_think),
                    Some(if effective_think { governed_budget } else { 0 }),
                )
            }
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let stop = if is_reasoning_model {
        Vec::new()
    } else {
        provider_stop_sequences(
            is_flm_serve,
            model_id,
            !req.tools.is_empty(),
            req.enable_thinking,
        )
    };
    let tools: Vec<OpenAiToolSpec<'_>> = req
        .tools
        .iter()
        .map(|s| tool_spec_to_openai_wire_for_target(s, target))
        .collect();

    let request = OpenAiChatCompletionsRequest {
        model: model_id,
        stream: true,
        prompt_cache_key,
        temperature,
        top_p,
        max_tokens,
        max_completion_tokens,
        enable_thinking,
        thinking_budget,
        stop,
        messages: wire_messages,
        tools,
    };

    serde_json::to_string(&request)
        .map_err(|err| format!("failed serializing OpenAI request body: {err}"))
}

fn tool_spec_to_openai_wire_for_target(
    spec: &ToolSpec,
    target: ProviderSchemaTarget,
) -> OpenAiToolSpec<'_> {
    OpenAiToolSpec {
        kind: OpenAiToolKind::Function,
        function: OpenAiToolFunctionSpec {
            name: spec.name.as_str(),
            description: spec.description.as_str(),
            parameters: sanitize_schema_for_provider(&spec.parameters, target),
        },
    }
}

fn serialize_openai_user_content(m: &Message) -> OpenAiUserContent {
    let raw_text = m
        .content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let (mut segments, has_media) = parse_text_media_segments_with_resolver(
        &raw_text,
        Some(&crate::attachments::lookup_cached_blob),
    );
    if !has_media {
        return OpenAiUserContent::Text(raw_text);
    }
    super::strip_hydrated_pdf_attachment_xml(&mut segments);
    let mut parts = Vec::with_capacity(segments.len());
    for seg in segments {
        match seg {
            ParsedMediaSegment::Text(t) => {
                if !t.is_empty() {
                    parts.push(OpenAiUserContentPart::Text { text: t });
                }
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Audio,
                mime_type,
                base64_data,
                ..
            } => {
                parts.push(OpenAiUserContentPart::InputAudio {
                    input_audio: OpenAiInputAudioPayload {
                        data: base64_data,
                        format: openai_audio_format_from_mime(&mime_type),
                    },
                });
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Document,
                mime_type,
                filename,
                base64_data,
                ..
            } if mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) => {
                parts.push(OpenAiUserContentPart::File {
                    file: OpenAiFilePayload {
                        filename: filename.unwrap_or_else(|| "document.pdf".to_owned()),
                        file_data: format!("data:{MIME_APPLICATION_PDF};base64,{base64_data}"),
                    },
                });
            }
            ParsedMediaSegment::Media {
                kind: ParsedMediaKind::Image,
                mime_type,
                base64_data,
                ..
            } if mime_type.to_ascii_lowercase().starts_with("image/") => {
                parts.push(OpenAiUserContentPart::ImageUrl {
                    image_url: OpenAiImageUrlPayload {
                        url: format!("data:{mime_type};base64,{base64_data}"),
                    },
                });
            }
            ParsedMediaSegment::Media {
                kind,
                filename,
                mime_type,
                base64_data,
                ..
            } => {
                let name_label = filename
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map_or_else(String::new, |n| format!(" '{n}'"));
                parts.push(OpenAiUserContentPart::Text {
                    text: format!(
                        "[{} attachment{name_label} ({mime_type}): {} base64 chars omitted — unsupported modality for OpenAI Chat Completions]",
                        kind.label(),
                        base64_data.len()
                    ),
                });
            }
        }
    }
    OpenAiUserContent::Parts(parts)
}

fn serialize_openai_assistant_message(
    m: &Message,
    include_reasoning_content: bool,
) -> OpenAiWireMessage<'_> {
    let raw_text = m
        .content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut tool_calls: Vec<OpenAiAssistantToolCall<'_>> = Vec::new();
    for p in &m.content {
        if let ContentPart::ToolCall {
            id,
            name,
            arguments,
        } = p
        {
            let args_str = if arguments.trim().is_empty() {
                "{}".to_owned()
            } else {
                arguments.clone()
            };
            tool_calls.push(OpenAiAssistantToolCall {
                id: id.as_str(),
                kind: OpenAiToolKind::Function,
                function: OpenAiToolCallFunction {
                    name: name.as_str(),
                    arguments: args_str,
                },
            });
        }
    }
    let content = if tool_calls.is_empty() {
        Some(raw_text)
    } else {
        let cleaned = strip_xml_tool_call_blocks(&raw_text);
        (!cleaned.is_empty()).then_some(cleaned)
    };
    let reasoning_content = if include_reasoning_content {
        let reasoning: String = m
            .content
            .iter()
            .filter_map(|p| match p {
                ContentPart::Reasoning(r) if !r.is_empty() => Some(r.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        (!reasoning.is_empty() || !tool_calls.is_empty()).then_some(reasoning)
    } else {
        None
    };
    OpenAiWireMessage::Assistant {
        content,
        reasoning_content,
        tool_calls,
    }
}

fn serialize_openai_message<'a>(
    m: &'a Message,
    include_reasoning_content: bool,
    out: &mut Vec<OpenAiWireMessage<'a>>,
) {
    match m.role {
        Role::System => {
            let text = m
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            out.push(OpenAiWireMessage::System { content: text });
        }
        Role::User => {
            out.push(OpenAiWireMessage::User {
                content: serialize_openai_user_content(m),
            });
        }
        Role::Assistant => {
            out.push(serialize_openai_assistant_message(
                m,
                include_reasoning_content,
            ));
        }
        Role::Tool => {
            for part in &m.content {
                if let ContentPart::ToolResult { id, output, .. } = part {
                    out.push(OpenAiWireMessage::Tool {
                        tool_call_id: id.as_str(),
                        content: strip_xml_tool_response_wrapper(output),
                    });
                }
            }
        }
    }
}

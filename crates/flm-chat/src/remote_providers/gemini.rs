#![forbid(unsafe_code)]
//! Google Gemini Native (`:streamGenerateContent?alt=sse`) request builder with
//! `thoughtSignature` preservation, multimodal `inlineData`, turn coalescing, and
//! thinking-mandatory model budget rules.

use std::collections::BTreeMap;

use flm_agent::{
    ContentPart, GenerateRequest, Role,
    sdk::remote_wire::{
        ParsedMediaSegment, is_gemini_thinking_capable_slug, is_gemini_thinking_mandatory_slug,
        parse_text_media_segments_with_resolver,
    },
    types::resolve_message_provider_meta,
};

use super::{
    DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, DEFAULT_GOVERNOR_REMAINING_TOKENS, ProviderSchemaTarget,
    compute_clamped_thinking_budget, parse_tool_arguments_json_object,
    sanitize_schema_for_provider,
    wire::{
        GEMINI_DYNAMIC_THINKING_BUDGET, GeminiContent, GeminiFunctionCall,
        GeminiFunctionDeclaration, GeminiFunctionResponse, GeminiFunctionResponsePayload,
        GeminiGenerateContentRequest, GeminiGenerationConfig, GeminiInlineData, GeminiPart,
        GeminiSystemInstruction, GeminiSystemPart, GeminiThinkingConfig, GeminiToolsEntry,
        GeminiWireRole,
    },
};

fn push_coalesced_gemini_content<'a>(
    contents: &mut Vec<GeminiContent<'a>>,
    role: GeminiWireRole,
    parts: Vec<GeminiPart<'a>>,
) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.extend(parts);
        if role == GeminiWireRole::User {
            let mut fn_resps = Vec::new();
            let mut others = Vec::new();
            for p in std::mem::take(&mut last.parts) {
                if matches!(p, GeminiPart::FunctionResponse { .. }) {
                    fn_resps.push(p);
                } else {
                    others.push(p);
                }
            }
            fn_resps.extend(others);
            last.parts = fn_resps;
        }
        return;
    }
    contents.push(GeminiContent { role, parts });
}

fn expand_gemini_user_text_segments(text: &str) -> Vec<GeminiPart<'static>> {
    let (mut segments, has_media) = parse_text_media_segments_with_resolver(
        text,
        Some(&crate::attachments::lookup_cached_blob),
    );
    if !has_media {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![GeminiPart::Text {
                text: text.to_owned(),
            }]
        };
    }
    super::strip_hydrated_pdf_attachment_xml(&mut segments);
    let mut out = Vec::new();
    for seg in segments {
        match seg {
            ParsedMediaSegment::Text(t) => {
                if !t.is_empty() {
                    out.push(GeminiPart::Text { text: t });
                }
            }
            ParsedMediaSegment::Media {
                mime_type,
                base64_data,
                ..
            } => {
                out.push(GeminiPart::InlineData {
                    inline_data: GeminiInlineData {
                        mime_type,
                        data: base64_data,
                    },
                });
            }
        }
    }
    out
}

fn collect_gemini_messages_and_system(
    req: &GenerateRequest,
) -> (Vec<GeminiSystemPart<'_>>, Vec<GeminiContent<'_>>) {
    let mut system_texts = Vec::new();
    let mut contents = Vec::new();
    let mut call_id_to_name: BTreeMap<&str, &str> = BTreeMap::new();
    for msg in &req.messages {
        for part in &msg.content {
            if let ContentPart::ToolCall { id, name, .. } = part {
                call_id_to_name.insert(id.as_str(), name.as_str());
            }
        }
    }

    for msg in &req.messages {
        match msg.role {
            Role::System => {
                for part in &msg.content {
                    if let ContentPart::Text(t) = part
                        && !t.trim().is_empty()
                    {
                        system_texts.push(GeminiSystemPart { text: t.as_str() });
                    }
                }
            }
            Role::User => {
                let mut parts: Vec<GeminiPart<'_>> = Vec::new();
                for part in &msg.content {
                    if let ContentPart::Text(t) = part
                        && !t.is_empty()
                    {
                        parts.extend(expand_gemini_user_text_segments(t));
                    }
                }
                push_coalesced_gemini_content(&mut contents, GeminiWireRole::User, parts);
            }
            Role::Assistant => {
                let meta_opt = resolve_message_provider_meta(msg);
                let has_tool_calls = msg
                    .content
                    .iter()
                    .any(|p| matches!(p, ContentPart::ToolCall { .. }));
                let mut fc_idx = 0usize;
                let mut parts = Vec::new();
                for part in &msg.content {
                    match part {
                        ContentPart::Reasoning(r) if !r.is_empty() => {
                            parts.push(GeminiPart::Thought {
                                thought: true,
                                text: r.as_str(),
                                thought_signature: meta_opt
                                    .as_ref()
                                    .and_then(|m| m.gemini_thought_signature.clone()),
                            });
                        }
                        ContentPart::Text(t) if !t.is_empty() => {
                            let text_val = if has_tool_calls {
                                flm_agent::sdk::remote_wire::strip_xml_tool_call_blocks(t)
                            } else {
                                t.clone()
                            };
                            if !text_val.is_empty() {
                                parts.push(GeminiPart::Text { text: text_val });
                            }
                        }
                        ContentPart::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            let sig = meta_opt.as_ref().and_then(|m| {
                                m.gemini_call_thought_signatures
                                    .iter()
                                    .find(|entry| {
                                        entry.call_id.as_deref() == Some(id.as_str())
                                            || (entry.call_index == fc_idx
                                                && entry.tool_name == *name)
                                    })
                                    .map(|entry| entry.thought_signature.clone())
                            });
                            fc_idx = fc_idx.saturating_add(1);
                            let args_obj = parse_tool_arguments_json_object(arguments);
                            parts.push(GeminiPart::FunctionCall {
                                function_call: GeminiFunctionCall {
                                    name: name.as_str(),
                                    args: args_obj,
                                },
                                thought_signature: sig,
                            });
                        }
                        _ => {}
                    }
                }
                push_coalesced_gemini_content(&mut contents, GeminiWireRole::Model, parts);
            }
            Role::Tool => {
                let mut parts = Vec::new();
                for part in &msg.content {
                    if let ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } = part
                    {
                        let resolved_name = call_id_to_name
                            .get(id.as_str())
                            .copied()
                            .unwrap_or(id.as_str());
                        parts.push(GeminiPart::FunctionResponse {
                            function_response: GeminiFunctionResponse {
                                name: resolved_name,
                                response: GeminiFunctionResponsePayload {
                                    output: output.as_str(),
                                    is_error: *is_error,
                                },
                            },
                        });
                    }
                }
                push_coalesced_gemini_content(&mut contents, GeminiWireRole::User, parts);
            }
        }
    }

    (system_texts, contents)
}

/// Serializes a [`GenerateRequest`] into a Google Gemini native REST request body.
///
/// # Errors
/// Returns an error if serialization fails.
pub fn build_gemini_native_body(req: &GenerateRequest) -> Result<String, String> {
    build_gemini_native_body_with_context(req, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS)
}

/// Serializes a [`GenerateRequest`] into a Google Gemini native REST request body with an explicit
/// `max_context` window for dynamic thinking budget governance (`L81.M`).
///
/// # Errors
/// Returns an error if serialization fails.
pub fn build_gemini_native_body_with_context(
    req: &GenerateRequest,
    max_context: usize,
) -> Result<String, String> {
    build_gemini_native_body_for_model("gemini", req, max_context)
}

/// Serializes a [`GenerateRequest`] into a Google Gemini native REST request body for `model_id`
/// with an explicit `max_context` window.
///
/// # Errors
/// Returns an error if serialization fails.
pub fn build_gemini_native_body_for_model(
    model_id: &str,
    req: &GenerateRequest,
    max_context: usize,
) -> Result<String, String> {
    let (system_texts, contents) = collect_gemini_messages_and_system(req);
    let system_instruction = (!system_texts.is_empty()).then_some(GeminiSystemInstruction {
        parts: system_texts,
    });

    let remaining_tokens = req
        .max_tokens
        .map_or(DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t.get() as usize);
    let max_output_tokens = req
        .max_tokens
        .map(flm_agent::TokenCount::get)
        .filter(|&m| m > 0);
    let governed_budget = compute_clamped_thinking_budget(max_context, remaining_tokens);
    let mandatory_thinking = is_gemini_thinking_mandatory_slug(model_id);
    let thinking_capable = is_gemini_thinking_capable_slug(model_id);
    let is_generic_gemini_alias = model_id.trim().eq_ignore_ascii_case("gemini");
    let thinking_config = match req.enable_thinking {
        Some(false) => {
            if mandatory_thinking || (!thinking_capable && !is_generic_gemini_alias) {
                None
            } else {
                Some(GeminiThinkingConfig {
                    include_thoughts: false,
                    thinking_budget: 0,
                })
            }
        }
        Some(true) if governed_budget == 0 => {
            if mandatory_thinking || (!thinking_capable && !is_generic_gemini_alias) {
                None
            } else {
                Some(GeminiThinkingConfig {
                    include_thoughts: false,
                    thinking_budget: 0,
                })
            }
        }
        Some(true) => {
            if !thinking_capable && !is_generic_gemini_alias {
                None
            } else {
                Some(GeminiThinkingConfig {
                    include_thoughts: true,
                    thinking_budget: i64::try_from(governed_budget)
                        .map_err(|err| format!("Gemini thinkingBudget overflowed i64: {err}"))?,
                })
            }
        }
        None => thinking_capable.then_some(GeminiThinkingConfig {
            include_thoughts: true,
            thinking_budget: GEMINI_DYNAMIC_THINKING_BUDGET,
        }),
    };

    let tools = if req.tools.is_empty() {
        Vec::new()
    } else {
        let decls: Vec<GeminiFunctionDeclaration<'_>> = req
            .tools
            .iter()
            .map(|t| {
                let sanitized =
                    sanitize_schema_for_provider(&t.parameters, ProviderSchemaTarget::Gemini);
                GeminiFunctionDeclaration {
                    name: t.name.as_str(),
                    description: t.description.as_str(),
                    parameters: sanitized.is_object().then_some(sanitized),
                }
            })
            .collect();
        vec![GeminiToolsEntry {
            function_declarations: decls,
        }]
    };

    let request = GeminiGenerateContentRequest {
        system_instruction,
        contents,
        tools,
        generation_config: GeminiGenerationConfig {
            temperature: req.temperature,
            top_p: req.top_p,
            max_output_tokens,
            thinking_config,
            stop_sequences: Vec::new(),
        },
    };

    serde_json::to_string(&request)
        .map_err(|err| format!("failed serializing Gemini request body: {err}"))
}

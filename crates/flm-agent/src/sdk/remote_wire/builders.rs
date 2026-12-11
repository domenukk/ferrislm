//! Provider request body builders (`OpenAI`, Google Gemini, and Anthropic Messages) for
//! [`super::super::remote_backend::SdkRemoteBackend`].

use std::collections::BTreeMap;

use super::{
    DEFAULT_MAX_OUTPUT_TOKENS, ROLE_ASSISTANT, ROLE_MODEL, ROLE_USER,
    is_gemini_thinking_capable_slug, is_gemini_thinking_mandatory_slug,
    is_openai_reasoning_model_slug, parse_json_args_or_empty, strip_xml_tool_call_blocks,
    strip_xml_tool_response_wrapper,
};
use crate::{
    agent_loop::{
        DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS, ProviderSchemaTarget, compute_clamped_thinking_budget,
        sanitize_schema_for_provider,
    },
    backend::GenerateRequest,
    message::{ContentPart, Message, Role},
    sdk::{
        models::RemoteModelSpec,
        remote_wire_types::{
            AnthropicContentBlock, AnthropicMessage, AnthropicMessageContent, AnthropicRequestBody,
            AnthropicThinkingPayload, AnthropicToolDef, GeminiContent, GeminiFunctionCall,
            GeminiFunctionDeclaration, GeminiFunctionResponse, GeminiFunctionResponsePayload,
            GeminiGenerationConfig, GeminiPart, GeminiRequestBody, GeminiSystemInstruction,
            GeminiTextPart, GeminiThinkingConfig, GeminiToolBundle, OpenAiFunctionCall,
            OpenAiFunctionDef, OpenAiMessage, OpenAiRequestBody, OpenAiToolCall, OpenAiToolDef,
        },
    },
    types::{AnthropicReasoningBlock, resolve_message_provider_meta},
};

const MIN_ANTHROPIC_THINKING_BUDGET_TOKENS: u32 = 1024;
const ANTHROPIC_THINKING_HEADROOM_TOKENS: u32 = 1024;
const ANTHROPIC_THINKING_ENABLED_KIND: &str = "enabled";
const GEMINI_DYNAMIC_THINKING_BUDGET: i64 = -1;

fn resolve_gemini_thinking_config(
    spec: &RemoteModelSpec,
    req: &GenerateRequest,
) -> Option<GeminiThinkingConfig> {
    if !is_gemini_thinking_capable_slug(&spec.model_id) {
        return None;
    }
    let mandatory_thinking = is_gemini_thinking_mandatory_slug(&spec.model_id);
    match req.enable_thinking {
        Some(false) => (!mandatory_thinking).then_some(GeminiThinkingConfig {
            include_thoughts: false,
            thinking_budget: 0,
        }),
        Some(true) => {
            if let Some(level) = spec.generation.thinking_level {
                let budget = level.thinking_budget_tokens();
                if budget == 0 && mandatory_thinking {
                    None
                } else {
                    Some(GeminiThinkingConfig {
                        include_thoughts: budget > 0,
                        thinking_budget: i64::from(budget),
                    })
                }
            } else {
                let max_ctx =
                    (spec.context_length as usize).max(DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS);
                let remaining = resolve_max_tokens(spec, req) as usize;
                let governed = compute_clamped_thinking_budget(max_ctx, remaining);
                let thinking_budget = match i64::try_from(governed) {
                    Ok(b) if b > 0 => b,
                    _ => GEMINI_DYNAMIC_THINKING_BUDGET,
                };
                Some(GeminiThinkingConfig {
                    include_thoughts: true,
                    thinking_budget,
                })
            }
        }
        None => spec.generation.thinking_level.and_then(|level| {
            let budget = level.thinking_budget_tokens();
            if budget == 0 && mandatory_thinking {
                None
            } else {
                Some(GeminiThinkingConfig {
                    include_thoughts: budget > 0,
                    thinking_budget: i64::from(budget),
                })
            }
        }),
    }
}

fn resolve_temp_top_p(spec: &RemoteModelSpec, req: &GenerateRequest) -> (f32, f32) {
    (
        spec.generation.temperature.unwrap_or(req.temperature),
        spec.generation.top_p.unwrap_or(req.top_p),
    )
}

fn resolve_max_tokens(spec: &RemoteModelSpec, req: &GenerateRequest) -> u32 {
    req.max_tokens
        .map(|t| t.0)
        .or(spec.generation.max_output_tokens)
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

fn collect_text_parts(parts: &[ContentPart]) -> String {
    parts
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text(t) if !t.is_empty() => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn append_openai_standard_message<'a>(msg: &'a Message, out: &mut Vec<OpenAiMessage<'a>>) {
    match msg.role {
        Role::System => {
            let text = collect_text_parts(&msg.content);
            if !text.is_empty() {
                out.push(OpenAiMessage::Text {
                    role: "system",
                    content: text,
                });
            }
        }
        Role::User => out.push(OpenAiMessage::Text {
            role: ROLE_USER,
            content: collect_text_parts(&msg.content),
        }),
        Role::Assistant => {
            let raw_text = collect_text_parts(&msg.content);
            let tool_calls: Vec<OpenAiToolCall<'a>> = msg
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => Some(OpenAiToolCall {
                        id: id.as_str(),
                        call_type: "function",
                        function: OpenAiFunctionCall {
                            name,
                            arguments: if arguments.trim().is_empty() {
                                "{}"
                            } else {
                                arguments.as_str()
                            },
                        },
                    }),
                    _ => None,
                })
                .collect();
            if tool_calls.is_empty() {
                out.push(OpenAiMessage::Text {
                    role: ROLE_ASSISTANT,
                    content: raw_text,
                });
            } else {
                let cleaned = strip_xml_tool_call_blocks(&raw_text);
                out.push(OpenAiMessage::AssistantToolCalls {
                    role: ROLE_ASSISTANT,
                    content: (!cleaned.is_empty()).then_some(cleaned),
                    tool_calls,
                });
            }
        }
        Role::Tool => {
            for part in &msg.content {
                if let ContentPart::ToolResult { id, output, .. } = part {
                    out.push(OpenAiMessage::ToolResult {
                        role: "tool",
                        tool_call_id: id.as_str(),
                        content: strip_xml_tool_response_wrapper(output),
                    });
                }
            }
        }
    }
}

pub(super) fn build_openai_body<'a>(
    spec: &'a RemoteModelSpec,
    req: &'a GenerateRequest,
) -> OpenAiRequestBody<'a> {
    let mut messages = Vec::with_capacity(req.messages.len());
    for msg in &req.messages {
        append_openai_standard_message(msg, &mut messages);
    }
    let is_reasoning = is_openai_reasoning_model_slug(&spec.model_id);
    let (temperature, top_p) = if is_reasoning {
        (None, None)
    } else {
        let (t, p) = resolve_temp_top_p(spec, req);
        (Some(t), Some(p))
    };
    let resolved_max = resolve_max_tokens(spec, req);
    let (max_tokens, max_completion_tokens) = if is_reasoning {
        (None, Some(resolved_max))
    } else {
        (Some(resolved_max), None)
    };
    let tools = req
        .tools
        .iter()
        .map(|t| OpenAiToolDef {
            tool_type: "function",
            function: OpenAiFunctionDef {
                name: t.name.as_str(),
                description: &t.description,
                parameters: sanitize_schema_for_provider(
                    &t.parameters,
                    ProviderSchemaTarget::OpenAi,
                ),
            },
        })
        .collect();
    OpenAiRequestBody {
        model: &spec.model_id,
        messages,
        stream: true,
        temperature,
        top_p,
        max_tokens,
        max_completion_tokens,
        tools,
    }
}

fn push_coalesced_gemini_content<'a>(
    contents: &mut Vec<GeminiContent<'a>>,
    role: &'static str,
    parts: Vec<GeminiPart<'a>>,
) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.extend(parts);
        if role == ROLE_USER {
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

fn append_gemini_message_entry<'a>(
    msg: &'a Message,
    call_id_to_name: &BTreeMap<&'a str, &'a str>,
    system_parts: &mut Vec<GeminiTextPart>,
    contents: &mut Vec<GeminiContent<'a>>,
) {
    match msg.role {
        Role::System => {
            let text = collect_text_parts(&msg.content);
            if !text.is_empty() {
                system_parts.push(GeminiTextPart { text });
            }
        }
        Role::User => {
            let text = collect_text_parts(&msg.content);
            if !text.is_empty() {
                push_coalesced_gemini_content(contents, ROLE_USER, vec![GeminiPart::Text { text }]);
            }
        }
        Role::Assistant => {
            let meta_opt = resolve_message_provider_meta(msg);
            let mut fc_idx = 0usize;
            let mut parts: Vec<GeminiPart<'a>> = Vec::new();
            for p in &msg.content {
                match p {
                    ContentPart::Reasoning(r) if !r.is_empty() => {
                        parts.push(GeminiPart::Thought {
                            thought: true,
                            text: r.clone(),
                            thought_signature: meta_opt
                                .as_ref()
                                .and_then(|m| m.gemini_thought_signature.clone()),
                        });
                    }
                    ContentPart::Text(t) if !t.is_empty() => {
                        parts.push(GeminiPart::Text { text: t.clone() });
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
                                        || (entry.call_index == fc_idx && entry.tool_name == *name)
                                })
                                .map(|entry| entry.thought_signature.clone())
                        });
                        fc_idx = fc_idx.saturating_add(1);
                        parts.push(GeminiPart::FunctionCall {
                            function_call: GeminiFunctionCall {
                                name,
                                args: parse_json_args_or_empty(arguments),
                            },
                            thought_signature: sig,
                        });
                    }
                    _ => {}
                }
            }
            push_coalesced_gemini_content(contents, ROLE_MODEL, parts);
        }
        Role::Tool => {
            let parts: Vec<GeminiPart<'a>> = msg
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } => Some(GeminiPart::FunctionResponse {
                        function_response: GeminiFunctionResponse {
                            name: call_id_to_name
                                .get(id.as_str())
                                .copied()
                                .unwrap_or(id.as_str()),
                            response: GeminiFunctionResponsePayload {
                                result: output,
                                is_error: *is_error,
                            },
                        },
                    }),
                    _ => None,
                })
                .collect();
            push_coalesced_gemini_content(contents, ROLE_USER, parts);
        }
    }
}

pub(super) fn build_gemini_body<'a>(
    spec: &RemoteModelSpec,
    req: &'a GenerateRequest,
) -> GeminiRequestBody<'a> {
    let mut system_parts = Vec::new();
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
        append_gemini_message_entry(msg, &call_id_to_name, &mut system_parts, &mut contents);
    }
    let (temperature, top_p) = resolve_temp_top_p(spec, req);
    let thinking_config = resolve_gemini_thinking_config(spec, req);
    let generation_config = GeminiGenerationConfig {
        temperature,
        top_p,
        max_output_tokens: req
            .max_tokens
            .map(|t| t.0)
            .or(spec.generation.max_output_tokens),
        thinking_config,
    };
    let tools = if req.tools.is_empty() {
        Vec::new()
    } else {
        vec![GeminiToolBundle {
            function_declarations: req
                .tools
                .iter()
                .map(|t| GeminiFunctionDeclaration {
                    name: t.name.as_str(),
                    description: &t.description,
                    parameters: sanitize_schema_for_provider(
                        &t.parameters,
                        ProviderSchemaTarget::Gemini,
                    ),
                })
                .collect(),
        }]
    };
    GeminiRequestBody {
        contents,
        generation_config,
        system_instruction: (!system_parts.is_empty()).then_some(GeminiSystemInstruction {
            parts: system_parts,
        }),
        tools,
    }
}

fn anthropic_content_into_blocks(
    content: AnthropicMessageContent<'_>,
) -> Vec<AnthropicContentBlock<'_>> {
    match content {
        AnthropicMessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![AnthropicContentBlock::Text { text }]
            }
        }
        AnthropicMessageContent::Blocks(blocks) => blocks,
    }
}

fn push_coalesced_anthropic_message<'a>(
    messages: &mut Vec<AnthropicMessage<'a>>,
    role: &'static str,
    new_blocks: Vec<AnthropicContentBlock<'a>>,
) {
    if new_blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && last.role == role
    {
        let prev = std::mem::replace(
            &mut last.content,
            AnthropicMessageContent::Blocks(Vec::new()),
        );
        let mut combined = anthropic_content_into_blocks(prev);
        combined.extend(new_blocks);
        if role == ROLE_USER {
            let mut tool_results = Vec::new();
            let mut others = Vec::new();
            for blk in combined {
                if matches!(blk, AnthropicContentBlock::ToolResult { .. }) {
                    tool_results.push(blk);
                } else {
                    others.push(blk);
                }
            }
            tool_results.extend(others);
            combined = tool_results;
        }
        last.content = AnthropicMessageContent::Blocks(combined);
        return;
    }
    let content = if new_blocks.len() == 1
        && matches!(new_blocks.first(), Some(AnthropicContentBlock::Text { .. }))
    {
        match new_blocks.into_iter().next() {
            Some(AnthropicContentBlock::Text { text }) => AnthropicMessageContent::Text(text),
            _ => AnthropicMessageContent::Blocks(Vec::new()),
        }
    } else {
        AnthropicMessageContent::Blocks(new_blocks)
    };
    messages.push(AnthropicMessage { role, content });
}

fn append_anthropic_message_entry<'a>(
    msg: &'a Message,
    include_reasoning_blocks: bool,
    system_texts: &mut Vec<String>,
    messages: &mut Vec<AnthropicMessage<'a>>,
) {
    match msg.role {
        Role::System => {
            let text = collect_text_parts(&msg.content);
            if !text.is_empty() {
                system_texts.push(text);
            }
        }
        Role::User => {
            let text = collect_text_parts(&msg.content);
            if !text.is_empty() {
                push_coalesced_anthropic_message(
                    messages,
                    ROLE_USER,
                    vec![AnthropicContentBlock::Text { text }],
                );
            }
        }
        Role::Assistant => {
            let mut blocks: Vec<AnthropicContentBlock<'a>> = Vec::new();
            if include_reasoning_blocks && let Some(meta) = resolve_message_provider_meta(msg) {
                for blk in meta.ordered_anthropic_blocks() {
                    match blk {
                        AnthropicReasoningBlock::Thinking {
                            thinking,
                            signature,
                        } if !signature.is_empty() => {
                            blocks.push(AnthropicContentBlock::Thinking {
                                thinking,
                                signature,
                            });
                        }
                        AnthropicReasoningBlock::RedactedThinking { data } if !data.is_empty() => {
                            blocks.push(AnthropicContentBlock::RedactedThinking { data });
                        }
                        _ => {}
                    }
                }
            }
            for p in &msg.content {
                match p {
                    ContentPart::Text(t) if !t.is_empty() => {
                        blocks.push(AnthropicContentBlock::Text { text: t.clone() });
                    }
                    ContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        blocks.push(AnthropicContentBlock::ToolUse {
                            id: id.as_str(),
                            name,
                            input: parse_json_args_or_empty(arguments),
                        });
                    }
                    ContentPart::Reasoning(_)
                    | ContentPart::Text(_)
                    | ContentPart::ToolResult { .. } => {}
                }
            }
            push_coalesced_anthropic_message(messages, ROLE_ASSISTANT, blocks);
        }
        Role::Tool => {
            let blocks: Vec<AnthropicContentBlock<'a>> = msg
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } => Some(AnthropicContentBlock::ToolResult {
                        tool_use_id: id.as_str(),
                        content: output,
                        is_error: *is_error,
                    }),
                    _ => None,
                })
                .collect();
            push_coalesced_anthropic_message(messages, ROLE_USER, blocks);
        }
    }
}

fn resolve_anthropic_thinking_and_sampling(
    spec: &RemoteModelSpec,
    req: &GenerateRequest,
    has_historical_reasoning_blocks: bool,
) -> (u32, Option<AnthropicThinkingPayload>, Option<f32>) {
    let base_max = resolve_max_tokens(spec, req);
    let spec_level_budget = spec
        .generation
        .thinking_level
        .map_or(0, crate::sdk::ThinkingLevel::thinking_budget_tokens);
    let want_thinking = match req.enable_thinking {
        Some(false) => false,
        Some(true) => spec.supports_reasoning,
        None => {
            spec.supports_reasoning && (spec_level_budget > 0 || has_historical_reasoning_blocks)
        }
    };
    if !want_thinking {
        return (base_max, None, spec.generation.temperature);
    }
    let max_ctx = (spec.context_length as usize).max(DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS);
    let governed = compute_clamped_thinking_budget(max_ctx, base_max as usize);
    let governed_u32 = u32::try_from(governed).unwrap_or(MIN_ANTHROPIC_THINKING_BUDGET_TOKENS);
    let budget_tokens = if spec_level_budget > 0 {
        spec_level_budget.max(MIN_ANTHROPIC_THINKING_BUDGET_TOKENS)
    } else {
        governed_u32.max(MIN_ANTHROPIC_THINKING_BUDGET_TOKENS)
    };
    let effective_max =
        base_max.max(budget_tokens.saturating_add(ANTHROPIC_THINKING_HEADROOM_TOKENS));
    (
        effective_max,
        Some(AnthropicThinkingPayload {
            kind: ANTHROPIC_THINKING_ENABLED_KIND,
            budget_tokens,
        }),
        None,
    )
}

pub(super) fn build_anthropic_body<'a>(
    spec: &'a RemoteModelSpec,
    req: &'a GenerateRequest,
) -> AnthropicRequestBody<'a> {
    let has_historical_reasoning_blocks = req.messages.iter().any(|msg| {
        msg.role == Role::Assistant
            && resolve_message_provider_meta(msg)
                .is_some_and(|m| !m.ordered_anthropic_blocks().is_empty())
    });
    let (max_tokens, thinking, temperature) =
        resolve_anthropic_thinking_and_sampling(spec, req, has_historical_reasoning_blocks);
    let include_reasoning_blocks = thinking.is_some();
    let mut system_texts = Vec::new();
    let mut messages = Vec::new();
    for msg in &req.messages {
        append_anthropic_message_entry(
            msg,
            include_reasoning_blocks,
            &mut system_texts,
            &mut messages,
        );
    }
    let tools = req
        .tools
        .iter()
        .map(|t| AnthropicToolDef {
            name: t.name.as_str(),
            description: &t.description,
            input_schema: sanitize_schema_for_provider(
                &t.parameters,
                ProviderSchemaTarget::Anthropic,
            ),
        })
        .collect();
    AnthropicRequestBody {
        model: &spec.model_id,
        max_tokens,
        messages,
        stream: true,
        system: (!system_texts.is_empty()).then(|| system_texts.join("\n\n")),
        thinking,
        temperature,
        tools,
    }
}

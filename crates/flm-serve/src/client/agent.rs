//! [`flm_agent::InferenceBackend`] integration for [`super::RemoteBackend`].
//!
//! Enforces `docs/design/application_surface.md` §15.2, `docs/design/serve.md` §16.6, and §17: seamless integration of remote client
//! with the agent task runtime and conversational loops.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use futures::StreamExt;
use serde::Serialize;
use tokio::sync::Mutex;

use crate::{
    api::dto::{
        ChatCompletionMessageToolCall, ChatCompletionRequest, ChatCompletionTool,
        FunctionCallPayload, FunctionDefinition, IncomingChatMessage, NamedFunctionChoice,
        ToolChoice,
    },
    client::{backend::RemoteBackend, error::RemoteClientError, stream::RemoteTokenEvent},
    names::{TOOL_CHOICE_AUTO, TOOL_CHOICE_NONE, TOOL_CHOICE_REQUIRED, TOOL_TYPE_FUNCTION},
};

const EMPTY_JSON_OBJECT_STR: &str = "{}";
const DEFAULT_ACCUMULATED_TOOL_NAME: &str = "tool";

#[derive(Debug, Default)]
struct AccumulatedToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct SerializedToolCallEnvelope<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    name: &'a str,
    arguments: serde_json::Value,
}

fn format_accumulated_tool_call(call: &AccumulatedToolCall) -> String {
    let resolved_name = if call.name.trim().is_empty() {
        DEFAULT_ACCUMULATED_TOOL_NAME
    } else {
        call.name.trim()
    };
    let trimmed_args = call.arguments.trim();
    let raw_args = if trimmed_args.is_empty() {
        EMPTY_JSON_OBJECT_STR
    } else {
        trimmed_args
    };
    let args_val = match serde_json::from_str::<serde_json::Value>(raw_args) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(error = %err, tool = resolved_name, "non-JSON streamed tool arguments; wrapping raw string");
            serde_json::Value::String(raw_args.to_owned())
        }
    };
    let envelope = SerializedToolCallEnvelope {
        id: call.id.as_deref().filter(|s| !s.is_empty()),
        name: resolved_name,
        arguments: args_val,
    };
    match serde_json::to_string(&envelope) {
        Ok(json) => format!("<tool_call>{json}</tool_call>"),
        Err(err) => {
            tracing::warn!(error = %err, "failed serializing accumulated tool call");
            format!(
                "<tool_call>{{\"name\":\"{resolved_name}\",\"arguments\":{raw_args}}}</tool_call>"
            )
        }
    }
}

/// Parse tool calls from accumulated `RemoteAgentHandle` text while preserving upstream IDs (`P1-4`).
///
/// Extracts explicit `call_...` / `toolu_...` identifiers via [`flm_agent::types::extract_explicit_tool_call_ids`].
#[must_use]
pub fn parse_remote_tool_calls(text: &str) -> (String, Vec<flm_agent::ParsedToolCall>) {
    let explicit_ids = flm_agent::types::extract_explicit_tool_call_ids(text);
    let outcome = flm_agent::parser::parse_tool_calls_outcome(text, 0, &|idx| {
        explicit_ids
            .get(idx)
            .and_then(Clone::clone)
            .unwrap_or_else(|| flm_agent::ToolCallId::new(format!("call_{}", idx + 1)))
    });
    for malformed in &outcome.malformed {
        tracing::warn!(
            reason = malformed.reason.as_str(),
            name = ?malformed.name,
            excerpt = %malformed.raw_excerpt,
            "malformed remote tool call excluded from parse_remote_tool_calls"
        );
    }
    (outcome.clean_text, outcome.calls)
}

fn map_agent_message(msg: &flm_agent::Message) -> Vec<IncomingChatMessage> {
    let role = match msg.role {
        flm_agent::Role::System => crate::api::dto::Role::System,
        flm_agent::Role::User => crate::api::dto::Role::User,
        flm_agent::Role::Assistant => crate::api::dto::Role::Assistant,
        flm_agent::Role::Tool => crate::api::dto::Role::Tool,
    };

    let mut text_parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut tool_result_messages = Vec::new();

    for part in &msg.content {
        match part {
            flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                text_parts.push(t.as_str());
            }
            flm_agent::ContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                tool_calls.push(ChatCompletionMessageToolCall {
                    id: id.to_string(),
                    tool_type: TOOL_TYPE_FUNCTION.to_owned(),
                    function: FunctionCallPayload {
                        name: name.clone(),
                        arguments: arguments.clone(),
                    },
                });
            }
            flm_agent::ContentPart::ToolResult {
                id,
                output,
                is_error,
            } => {
                if *is_error {
                    tracing::debug!(id = %id, "Tool invocation returned error output");
                }
                tool_result_messages.push(IncomingChatMessage {
                    role: crate::api::dto::Role::Tool,
                    content: Some(output.as_str().into()),
                    images: None,
                    reasoning_content: None,
                    name: None,
                    tool_call_id: Some(id.to_string()),
                    tool_calls: None,
                });
            }
        }
    }

    if !tool_result_messages.is_empty() && text_parts.is_empty() && tool_calls.is_empty() {
        return tool_result_messages;
    }

    let content = if text_parts.is_empty() {
        None
    } else {
        Some(text_parts.join("\n").into())
    };
    let tool_calls_opt = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };
    let mut out = vec![IncomingChatMessage {
        role,
        content,
        images: None,
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: tool_calls_opt,
    }];
    out.extend(tool_result_messages);
    out
}

fn map_agent_tools(tools: &[flm_agent::ToolSpec]) -> Option<Vec<ChatCompletionTool>> {
    if tools.is_empty() {
        return None;
    }
    Some(
        tools
            .iter()
            .map(|spec| ChatCompletionTool {
                tool_type: TOOL_TYPE_FUNCTION.to_owned(),
                function: FunctionDefinition {
                    name: spec.name.as_str().to_owned(),
                    description: Some(spec.description.clone()),
                    parameters: Some(spec.parameters.clone()),
                    strict: None,
                },
            })
            .collect(),
    )
}

fn map_agent_tool_choice(choice: &flm_agent::ToolChoice) -> ToolChoice {
    match choice {
        flm_agent::ToolChoice::Auto => ToolChoice::Mode(TOOL_CHOICE_AUTO.to_owned()),
        flm_agent::ToolChoice::None => ToolChoice::Mode(TOOL_CHOICE_NONE.to_owned()),
        flm_agent::ToolChoice::Required => ToolChoice::Mode(TOOL_CHOICE_REQUIRED.to_owned()),
        flm_agent::ToolChoice::Named(name) => ToolChoice::Named {
            choice_type: TOOL_TYPE_FUNCTION.to_owned(),
            function: NamedFunctionChoice { name: name.clone() },
        },
    }
}

/// Build a wire [`ChatCompletionRequest`] from a [`flm_agent::GenerateRequest`] and `model_name`,
/// preserving tool declarations, tool choice, sampling parameters, and thinking toggles.
#[must_use]
pub(super) fn build_remote_chat_request(
    model_name: &str,
    req: &flm_agent::GenerateRequest,
) -> ChatCompletionRequest {
    let messages = req.messages.iter().flat_map(map_agent_message).collect();
    let max_tokens = req.max_tokens.map(|c| c.get() as usize);
    ChatCompletionRequest {
        model: Some(model_name.to_owned()),
        messages,
        temperature: Some(req.temperature),
        top_p: Some(req.top_p),
        top_k: req.top_k,
        max_tokens,
        max_completion_tokens: None,
        stream: Some(true),
        stream_options: None,
        n: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        service_tier: None,
        seed: req.seed,
        greedy: Some(req.temperature <= 0.0),
        tools: map_agent_tools(&req.tools),
        tool_choice: req.tool_choice.as_ref().map(map_agent_tool_choice),
        parallel_tool_calls: None,
        response_format: None,
        enable_thinking: req.enable_thinking,
        ..ChatCompletionRequest::default()
    }
}

struct RemoteAgentStreamState {
    stream: futures::stream::BoxStream<'static, Result<RemoteTokenEvent, RemoteClientError>>,
    open_tool_calls: BTreeMap<usize, AccumulatedToolCall>,
    pending_events: VecDeque<flm_agent::TokenEvent>,
}

impl RemoteAgentStreamState {
    fn flush_open_tool_calls(&mut self) {
        let drained = std::mem::take(&mut self.open_tool_calls);
        for (_idx, call) in drained {
            self.pending_events
                .push_back(flm_agent::TokenEvent::Content(
                    format_accumulated_tool_call(&call),
                ));
        }
    }
}

/// Active generation handle streaming events from a remote Flm server.
pub struct RemoteAgentHandle {
    state: Mutex<RemoteAgentStreamState>,
    aborted: Arc<AtomicBool>,
}

impl RemoteAgentHandle {
    /// Wrap a boxed [`RemoteTokenEvent`] stream into a [`RemoteAgentHandle`].
    #[must_use]
    pub fn from_stream(
        stream: futures::stream::BoxStream<'static, Result<RemoteTokenEvent, RemoteClientError>>,
    ) -> Self {
        Self {
            state: Mutex::new(RemoteAgentStreamState {
                stream,
                open_tool_calls: BTreeMap::new(),
                pending_events: VecDeque::new(),
            }),
            aborted: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl fmt::Debug for RemoteAgentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteAgentHandle")
            .field("aborted", &self.aborted.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl flm_agent::GenerationHandle for RemoteAgentHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::Relaxed) {
                return None;
            }
            let mut guard = self.state.lock().await;
            if let Some(pending) = guard.pending_events.pop_front() {
                return Some(pending);
            }
            while let Some(res) = guard.stream.next().await {
                if self.aborted.load(Ordering::Relaxed) {
                    return None;
                }
                match res {
                    Ok(RemoteTokenEvent::Content(text)) => {
                        if !guard.open_tool_calls.is_empty() {
                            guard.flush_open_tool_calls();
                            guard
                                .pending_events
                                .push_back(flm_agent::TokenEvent::Content(text));
                            return guard.pending_events.pop_front();
                        }
                        return Some(flm_agent::TokenEvent::Content(text));
                    }
                    Ok(RemoteTokenEvent::Reasoning(text)) => {
                        if !guard.open_tool_calls.is_empty() {
                            guard.flush_open_tool_calls();
                            guard
                                .pending_events
                                .push_back(flm_agent::TokenEvent::Reasoning(text));
                            return guard.pending_events.pop_front();
                        }
                        return Some(flm_agent::TokenEvent::Reasoning(text));
                    }
                    Ok(RemoteTokenEvent::Done { .. }) => {
                        if !guard.open_tool_calls.is_empty() {
                            guard.flush_open_tool_calls();
                            guard
                                .pending_events
                                .push_back(flm_agent::TokenEvent::Finish);
                            return guard.pending_events.pop_front();
                        }
                        return Some(flm_agent::TokenEvent::Finish);
                    }
                    Ok(RemoteTokenEvent::ToolCall(tool_call)) => {
                        let entry = guard.open_tool_calls.entry(tool_call.index).or_default();
                        if let Some(id) = tool_call.id.filter(|s| !s.trim().is_empty()) {
                            entry.id = Some(id);
                        }
                        if let Some(func) = tool_call.function {
                            if let Some(name) = func.name.filter(|s| !s.trim().is_empty()) {
                                entry.name = name;
                            }
                            if let Some(args_delta) = func.arguments {
                                entry.arguments.push_str(&args_delta);
                            }
                        }
                    }
                    Ok(RemoteTokenEvent::Error(err)) => {
                        return Some(flm_agent::TokenEvent::Error(err));
                    }
                    Err(err) => {
                        return Some(flm_agent::TokenEvent::Error(err.to_string()));
                    }
                }
            }
            if !guard.open_tool_calls.is_empty() {
                guard.flush_open_tool_calls();
                return guard.pending_events.pop_front();
            }
            drop(guard);
            None
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::Release);
    }
}

impl flm_agent::InferenceBackend for RemoteBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        self.agent_caps()
    }

    fn model_id(&self) -> &str {
        self.model_name()
    }

    fn available_models(&self) -> Vec<serde_json::Value> {
        flm_agent::backend::build_available_model_card(self.model_name(), self.agent_caps())
            .into_iter()
            .collect()
    }

    fn generate(&self, req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        Box::pin(async move {
            let chat_req = build_remote_chat_request(self.model_name(), &req);

            let stream = self
                .stream_chat_events(&chat_req)
                .await
                .map_err(|e| e.to_string())?;

            let handle: Box<dyn flm_agent::GenerationHandle> =
                Box::new(RemoteAgentHandle::from_stream(stream));
            Ok(handle)
        })
    }
}

#[cfg(test)]
mod tests {
    use flm_agent::GenerationHandle as _;

    use super::*;
    use crate::api::dto::{ChatCompletionChunkDeltaToolCall, FunctionCallDeltaPayload};

    #[test]
    fn test_build_remote_chat_request_forwards_tools_and_tool_choice() {
        let tool_name = flm_agent::types::ToolName::new("get_weather");
        let spec = flm_agent::ToolSpec::new(
            tool_name,
            "Fetch weather by city",
            serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
        );
        let req = flm_agent::GenerateRequest {
            messages: vec![flm_agent::Message::user("Weather in Zurich?")],
            temperature: 0.2,
            top_p: 0.9,
            top_k: Some(40),
            seed: Some(42),
            tools: vec![spec],
            tool_choice: Some(flm_agent::ToolChoice::Named("get_weather".to_owned())),
            ..flm_agent::GenerateRequest::default()
        };

        let wire = build_remote_chat_request("qwen3-test", &req);
        assert_eq!(wire.model.as_deref(), Some("qwen3-test"));
        assert_eq!(wire.top_k, Some(40));
        assert_eq!(wire.seed, Some(42));
        let tools = wire.tools.expect("tools must be forwarded");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "get_weather");
        assert_eq!(
            tools[0].function.description.as_deref(),
            Some("Fetch weather by city")
        );
        assert_eq!(
            wire.tool_choice,
            Some(ToolChoice::Named {
                choice_type: TOOL_TYPE_FUNCTION.to_owned(),
                function: NamedFunctionChoice {
                    name: "get_weather".to_owned(),
                },
            })
        );
    }

    #[tokio::test]
    async fn test_remote_agent_handle_streams_tool_call_deltas_into_parseable_tool_calls() {
        let events = vec![
            Ok(RemoteTokenEvent::ToolCall(
                ChatCompletionChunkDeltaToolCall {
                    index: 0,
                    id: Some("call_1".to_owned()),
                    tool_type: Some(TOOL_TYPE_FUNCTION.to_owned()),
                    function: Some(FunctionCallDeltaPayload {
                        name: Some("get_weather".to_owned()),
                        arguments: Some("{\"city\":".to_owned()),
                    }),
                },
            )),
            Ok(RemoteTokenEvent::ToolCall(
                ChatCompletionChunkDeltaToolCall {
                    index: 0,
                    id: None,
                    tool_type: None,
                    function: Some(FunctionCallDeltaPayload {
                        name: None,
                        arguments: Some("\"Zurich\"}".to_owned()),
                    }),
                },
            )),
            Ok(RemoteTokenEvent::Done {
                finish_reason: Some("tool_calls".to_owned()),
            }),
        ];
        let stream = futures::stream::iter(events).boxed();
        let mut handle = RemoteAgentHandle::from_stream(stream);
        let mut assembled = String::new();
        let mut saw_finish = false;
        while let Some(ev) = handle.next_event().await {
            match ev {
                flm_agent::TokenEvent::Content(delta) => assembled.push_str(&delta),
                flm_agent::TokenEvent::Finish => {
                    saw_finish = true;
                    break;
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(saw_finish, "stream must emit Finish after tool call");
        let (_text, parsed) = flm_agent::parse_tool_calls(&assembled);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "get_weather");
        assert_eq!(parsed[0].arguments["city"], "Zurich");
    }
}

//! Streaming adapter forwarding [`flm_agent::ChatResponseHandle`] events onto
//! [`agy_bridge::streaming::ChatResponseWriter`].

use std::fmt::Write as _;

use crate::{
    constants::{DEFAULT_TRAJECTORY_ID, EMPTY_STR, STEP_ID_SEPARATOR, STEP_INDEX_DECIMAL_CAPACITY},
    convert::{convert_usage, stream_error_from_flm},
};

struct StreamForwarderState {
    text_parser: flm_agent::StreamingToolParser,
    pending_tool_calls: Vec<agy_bridge::types::ToolCallInfo>,
    parsed_inline_tool_calls: Vec<agy_bridge::types::ToolCallInfo>,
    step_clean_text: String,
    trajectory_id: String,
    writer: agy_bridge::streaming::ChatResponseWriter,
}

impl StreamForwarderState {
    #[must_use]
    const fn new(trajectory_id: String, writer: agy_bridge::streaming::ChatResponseWriter) -> Self {
        Self {
            text_parser: flm_agent::StreamingToolParser::new(),
            pending_tool_calls: Vec::new(),
            parsed_inline_tool_calls: Vec::new(),
            step_clean_text: String::new(),
            trajectory_id,
            writer,
        }
    }

    async fn forward_single_chunk(&mut self, chunk: flm_agent::StreamChunk) {
        match chunk {
            flm_agent::StreamChunk::Text(raw_delta) => {
                for ev in self.text_parser.push(&raw_delta) {
                    self.emit_parsed_stream_event(ev).await;
                }
            }
            flm_agent::StreamChunk::Thought(thought_delta) => {
                if !thought_delta.is_empty() {
                    self.writer.emit_thought(thought_delta).await;
                }
            }
            flm_agent::StreamChunk::ToolCall {
                id,
                name,
                arguments,
            } => {
                self.flush_parser_events().await;
                self.text_parser = flm_agent::StreamingToolParser::new();
                if let Some(pos) = self
                    .parsed_inline_tool_calls
                    .iter()
                    .position(|c| c.name == name)
                {
                    let _consumed = self.parsed_inline_tool_calls.remove(pos);
                }
                let args_val = parse_json_or_string_owned(arguments);
                self.pending_tool_calls
                    .push(agy_bridge::types::ToolCallInfo {
                        name: name.clone(),
                        args: args_val.clone(),
                        id: Some(id.clone()),
                        canonical_path: None,
                    });
                self.writer
                    .emit_tool_call(agy_bridge::streaming::ToolCallEvent {
                        name,
                        args: args_val,
                        id: Some(id),
                        canonical_path: None,
                    })
                    .await;
            }
            flm_agent::StreamChunk::ToolResult {
                id,
                name,
                output,
                is_error,
            } => {
                let tool_result = if is_error {
                    agy_bridge::types::ToolResult {
                        name,
                        id: Some(id),
                        result: serde_json::Value::Null,
                        error: Some(output),
                    }
                } else {
                    agy_bridge::types::ToolResult {
                        name,
                        id: Some(id),
                        result: parse_json_or_string_owned(output),
                        error: None,
                    }
                };
                self.writer
                    .emit_event(agy_bridge::ResponseEvent::ToolResult(tool_result))
                    .await;
            }
            flm_agent::StreamChunk::Step(flm_step) => {
                self.flush_parser_events().await;
                self.flush_unclaimed_inline_tool_calls().await;
                self.text_parser = flm_agent::StreamingToolParser::new();
                let agy_step = self.build_agy_step(flm_step);
                self.writer.emit_step(agy_step).await;
            }
        }
    }

    async fn flush_parser_events(&mut self) {
        for ev in self.text_parser.finish() {
            self.emit_parsed_stream_event(ev).await;
        }
    }

    async fn flush_unclaimed_inline_tool_calls(&mut self) {
        for info in std::mem::take(&mut self.parsed_inline_tool_calls) {
            self.writer
                .emit_tool_call(agy_bridge::streaming::ToolCallEvent {
                    name: info.name.clone(),
                    args: info.args.clone(),
                    id: info.id.clone(),
                    canonical_path: info.canonical_path.clone(),
                })
                .await;
            self.pending_tool_calls.push(info);
        }
    }

    async fn emit_parsed_stream_event(&mut self, ev: flm_agent::StreamEvent) {
        match ev {
            flm_agent::StreamEvent::Content(clean_text) => {
                if !clean_text.is_empty() {
                    self.step_clean_text.push_str(&clean_text);
                    self.writer.emit_text(clean_text).await;
                }
            }
            flm_agent::StreamEvent::Reasoning(inline_thought) => {
                if !inline_thought.is_empty() {
                    self.writer.emit_thought(inline_thought).await;
                }
            }
            flm_agent::StreamEvent::ToolCall(delta) => {
                if delta.is_complete
                    && let Some(name) = delta.name
                {
                    let args_val = delta
                        .parsed_arguments
                        .unwrap_or_else(|| parse_json_or_string_owned(delta.arguments_buffer));
                    self.parsed_inline_tool_calls
                        .push(agy_bridge::types::ToolCallInfo {
                            name,
                            args: args_val,
                            id: Some(delta.id.as_str().to_owned()),
                            canonical_path: None,
                        });
                }
            }
        }
    }

    fn build_agy_step(&mut self, flm_step: flm_agent::Step) -> agy_bridge::Step {
        let mut step_calls = std::mem::take(&mut self.pending_tool_calls);
        if step_calls.is_empty() && !flm_step.tool_calls.is_empty() {
            step_calls = flm_step
                .tool_calls
                .iter()
                .map(|tool_name| agy_bridge::types::ToolCallInfo {
                    name: tool_name.clone(),
                    args: serde_json::Value::Null,
                    id: None,
                    canonical_path: None,
                })
                .collect();
        }

        let has_clean_text = !self.step_clean_text.is_empty();
        let content_delta = self.step_clean_text.clone();
        let content = std::mem::take(&mut self.step_clean_text);
        let has_tools = !step_calls.is_empty();

        let (step_type, target) = if has_tools {
            (
                agy_bridge::types::StepType::ToolCall,
                agy_bridge::types::StepTarget::Environment,
            )
        } else if has_clean_text {
            (
                agy_bridge::types::StepType::TextResponse,
                agy_bridge::types::StepTarget::User,
            )
        } else if !flm_step.thought.is_empty() {
            (
                agy_bridge::types::StepType::Thinking,
                agy_bridge::types::StepTarget::User,
            )
        } else {
            (
                agy_bridge::types::StepType::Unknown,
                agy_bridge::types::StepTarget::Unspecified,
            )
        };

        let step_id = format_step_id(&self.trajectory_id, flm_step.index);

        let builder = agy_bridge::Step::builder()
            .id(step_id)
            .step_index(flm_step.index)
            .trajectory_id(&self.trajectory_id)
            .cascade_id(&self.trajectory_id)
            .depth(flm_step.depth)
            .step_type(step_type)
            .source(agy_bridge::types::StepSource::Model)
            .target(target)
            .status(agy_bridge::types::StepStatus::Done)
            .content(content)
            .content_delta(content_delta)
            .thinking(flm_step.thought.clone())
            .thinking_delta(flm_step.thought)
            .tool_calls(step_calls)
            .is_complete_response(!has_tools);

        match flm_step.workflow_progress {
            Some(wp) => builder
                .workflow_progress(convert_workflow_progress(wp))
                .build(),
            None => builder.build(),
        }
    }
}

/// Spawns an asynchronous task forwarding all streaming events, steps, usage metadata,
/// and structured JSON outputs from `flm_stream` to `writer`.
pub(crate) fn spawn_chat_stream_forwarder(
    mut flm_stream: flm_agent::ChatResponseHandle,
    writer: agy_bridge::streaming::ChatResponseWriter,
    trajectory_id: Option<String>,
) {
    let resolved_traj_id = match trajectory_id {
        Some(id) if !id.is_empty() => id,
        Some(_) | None => DEFAULT_TRAJECTORY_ID.to_owned(),
    };

    tokio::spawn(async move {
        let mut state = StreamForwarderState::new(resolved_traj_id, writer);

        while let Some(chunk_res) = flm_stream.next_chunk().await {
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(flm_err) => {
                    if !state.writer.is_abandoned() {
                        state.flush_parser_events().await;
                        state.flush_unclaimed_inline_tool_calls().await;
                        if let Some(usage) = flm_stream.usage() {
                            state.writer.set_usage(convert_usage(&usage));
                        }
                        if let Err(send_err) = state
                            .writer
                            .send_error(stream_error_from_flm(&flm_err))
                            .await
                        {
                            tracing::debug!(
                                error = %send_err,
                                "agy-bridge error receiver dropped before stream error delivery"
                            );
                        }
                    }
                    return;
                }
            };

            if !state.writer.is_abandoned() {
                state.forward_single_chunk(chunk).await;
            }
        }

        if !state.writer.is_abandoned() {
            state.flush_parser_events().await;
            state.flush_unclaimed_inline_tool_calls().await;
        }

        if let Some(usage) = flm_stream.usage() {
            state.writer.set_usage(convert_usage(&usage));
        }
        if let Some(structured) = flm_stream.structured_output() {
            state.writer.set_structured_output(structured);
        }
    });
}

#[must_use]
fn format_step_id(trajectory_id: &str, index: u32) -> String {
    let mut step_id = String::with_capacity(
        trajectory_id
            .len()
            .saturating_add(STEP_ID_SEPARATOR.len())
            .saturating_add(STEP_INDEX_DECIMAL_CAPACITY),
    );
    step_id.push_str(trajectory_id);
    step_id.push_str(STEP_ID_SEPARATOR);
    if let Err(err) = write!(step_id, "{index}") {
        tracing::error!(error = %err, "failed formatting step index into String");
    }
    step_id
}

#[must_use]
fn convert_workflow_progress(wp: flm_agent::WorkflowProgress) -> agy_bridge::WorkflowProgress {
    agy_bridge::WorkflowProgress::builder()
        .script_path(wp.script_path.as_deref().unwrap_or(EMPTY_STR))
        .script(wp.script.as_deref().unwrap_or(EMPTY_STR))
        .description(wp.description.as_deref().unwrap_or(EMPTY_STR))
        .output(wp.output)
        .build()
}

#[must_use]
fn parse_json_or_string_owned(raw: String) -> serde_json::Value {
    match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(val) => val,
        Err(not_json) => {
            tracing::trace!(error = %not_json, "retaining plain-string tool payload as Value::String");
            serde_json::Value::String(raw)
        }
    }
}

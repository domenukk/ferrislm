#![forbid(unsafe_code)]
//! Token estimation heuristics and counting interfaces for context planning.

use std::fmt;

use crate::{
    message::{ContentPart, Message},
    tool::ToolSpec,
};

/// Trait for measuring or estimating token length of text.
pub trait TokenCounter: Send + Sync + fmt::Debug {
    /// Returns the estimated or exact token count for the given text.
    fn count_tokens(&self, text: &str) -> u32;
}

/// Character-based token estimator approximating ~4 bytes per token.
#[derive(Debug, Clone, Copy, Default)]
pub struct CharTokenEstimator;

impl TokenCounter for CharTokenEstimator {
    fn count_tokens(&self, text: &str) -> u32 {
        if text.is_empty() {
            return 0;
        }
        match u32::try_from(text.len().div_ceil(4)) {
            Ok(tokens) => tokens,
            Err(err) => {
                tracing::warn!(error = %err, len = text.len(), "Text token estimate exceeded u32, clamping");
                u32::MAX
            }
        }
    }
}

/// Token counter backed by [`crate::backend::InferenceBackend::count_tokens`] (`L114.A.5`).
#[derive(Debug, Clone)]
pub struct BackendTokenCounter {
    backend: std::sync::Arc<dyn crate::backend::InferenceBackend>,
}

impl BackendTokenCounter {
    /// Creates a new [`BackendTokenCounter`] delegating to `backend.count_tokens(text)`.
    #[must_use]
    pub fn new(backend: std::sync::Arc<dyn crate::backend::InferenceBackend>) -> Self {
        Self { backend }
    }
}

impl TokenCounter for BackendTokenCounter {
    fn count_tokens(&self, text: &str) -> u32 {
        self.backend
            .count_tokens(text)
            .map_or(0, crate::types::TokenCount::get)
    }
}

/// Estimates token count for a single message part.
#[must_use]
pub fn estimate_content_part_tokens(part: &ContentPart, counter: &dyn TokenCounter) -> u32 {
    match part {
        ContentPart::Text(t) => counter.count_tokens(t),
        ContentPart::Reasoning(r) => counter.count_tokens(r),
        ContentPart::ToolCall {
            name, arguments, ..
        } => {
            let name_toks = counter.count_tokens(name);
            let args_toks = counter.count_tokens(arguments);
            name_toks.saturating_add(args_toks).saturating_add(4)
        }
        ContentPart::ToolResult { output, .. } => counter.count_tokens(output).saturating_add(4),
    }
}

/// Estimates total token cost of a [`Message`].
#[must_use]
pub fn estimate_message_tokens(msg: &Message, counter: &dyn TokenCounter) -> u32 {
    let mut total: u32 = 4; // Envelope overhead per message
    for part in &msg.content {
        total = total.saturating_add(estimate_content_part_tokens(part, counter));
    }
    total
}

/// Estimates total token cost of a sequence of [`Message`]s.
#[must_use]
pub fn estimate_messages_tokens(messages: &[Message], counter: &dyn TokenCounter) -> u32 {
    let mut total: u32 = 0;
    for msg in messages {
        total = total.saturating_add(estimate_message_tokens(msg, counter));
    }
    total
}

/// Estimates token overhead of a single [`ToolSpec`] schema and instruction definition.
#[must_use]
pub fn estimate_tool_spec_tokens(tool: &ToolSpec, counter: &dyn TokenCounter) -> u32 {
    let name_toks = counter.count_tokens(&tool.name);
    let desc_toks = counter.count_tokens(&tool.description);
    let schema_str = tool.parameters.to_string();
    let schema_toks = counter.count_tokens(&schema_str);
    name_toks
        .saturating_add(desc_toks)
        .saturating_add(schema_toks)
        .saturating_add(8)
}

/// Estimates token overhead of multiple [`ToolSpec`]s.
#[must_use]
pub fn estimate_tool_specs_tokens(tools: &[ToolSpec], counter: &dyn TokenCounter) -> u32 {
    let mut total: u32 = 0;
    for tool in tools {
        total = total.saturating_add(estimate_tool_spec_tokens(tool, counter));
    }
    total
}

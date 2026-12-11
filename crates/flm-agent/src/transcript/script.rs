#![forbid(unsafe_code)]
//! Scripted `MockBackend` directives for deterministic GPU-free testing.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    types::TokenCount,
};

/// Kind of emission action in a script directive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DirectiveKind {
    /// Emit text content tokens.
    Text,
    /// Emit reasoning tokens.
    Reasoning,
    /// Finish generation.
    Done,
    /// Fail generation with an error.
    Fail,
    /// Custom emission action.
    #[serde(untagged)]
    Custom(String),
}

/// Directive executed by [`MockScriptBackend`] during scripted inference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ScriptDirective {
    /// Emit action: `text`, `reasoning`, `done`, `fail`.
    #[serde(default)]
    pub emit: Option<DirectiveKind>,
    /// Text chunk payload for text or reasoning emission.
    #[serde(default)]
    pub text: Option<String>,
    /// Termination reason for `done` emission (`stop`, `tool_calls`, `end_of_sequence`, etc.).
    #[serde(default)]
    pub reason: Option<String>,
    /// Simulated per-delta token count chunking.
    #[serde(default)]
    pub tokens_per_delta: Option<usize>,
    /// Simulated delay before emission in milliseconds.
    #[serde(default)]
    pub delay_ms: Option<u64>,
    /// Expected prompt substring assertion.
    #[serde(default)]
    pub expect_prompt_contains: Option<String>,
    /// Error message for `fail` emit action.
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Default)]
struct MockScriptState {
    directives: Vec<ScriptDirective>,
    cursor: usize,
}

/// Scripted mock inference backend that returns deterministic responses according to directives.
#[derive(Debug, Clone)]
pub struct MockScriptBackend {
    caps: BackendCaps,
    state: Arc<Mutex<MockScriptState>>,
}

impl MockScriptBackend {
    /// Creates a new `MockScriptBackend` with the specified scripted directives.
    #[must_use]
    pub fn new(directives: Vec<ScriptDirective>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            state: Arc::new(Mutex::new(MockScriptState {
                directives,
                cursor: 0,
            })),
        }
    }

    /// Parses a JSONL string of script directives.
    ///
    /// # Errors
    ///
    /// Returns [`serde_json::Error`] if any line is invalid JSON.
    pub fn from_jsonl(jsonl: &str) -> Result<Self, serde_json::Error> {
        let mut directives = Vec::new();
        for line in jsonl.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let directive: ScriptDirective = serde_json::from_str(trimmed)?;
                directives.push(directive);
            }
        }
        Ok(Self::new(directives))
    }

    /// Resets the script cursor back to the beginning.
    ///
    /// # Errors
    ///
    /// Returns error string if mutex lock is poisoned.
    pub fn reset(&self) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|e| format!("mutex poisoned: {e}"))?;
        state.cursor = 0;
        drop(state);
        Ok(())
    }

    /// Appends new directives to the script.
    ///
    /// # Errors
    ///
    /// Returns error string if mutex lock is poisoned.
    pub fn append_directives(
        &self,
        mut new_directives: Vec<ScriptDirective>,
    ) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|e| format!("mutex poisoned: {e}"))?;
        state.directives.append(&mut new_directives);
        drop(state);
        Ok(())
    }

    /// Returns the current execution cursor position.
    ///
    /// # Errors
    ///
    /// Returns error string if mutex lock is poisoned.
    pub fn cursor(&self) -> Result<usize, String> {
        let state = self
            .state
            .lock()
            .map_err(|e| format!("mutex poisoned: {e}"))?;
        Ok(state.cursor)
    }
}

#[derive(Debug)]
struct ScriptedGenerationHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
    delay: Duration,
}

impl GenerationHandle for ScriptedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let delay = self.delay;
        let event = if self.cursor < self.events.len() {
            let ev = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            ev
        } else {
            None
        };

        Box::pin(async move {
            if delay > Duration::ZERO {
                tokio::time::sleep(delay).await;
            }
            event
        })
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

fn emit_text_chunks(text: &str, tokens_per_delta: Option<usize>, events: &mut Vec<TokenEvent>) {
    if let Some(chunk_size) = tokens_per_delta.filter(|&s| s > 0) {
        for chunk in text.as_bytes().chunks(chunk_size) {
            let s = String::from_utf8_lossy(chunk).into_owned();
            events.push(TokenEvent::Content(s));
        }
        return;
    }
    events.push(TokenEvent::Content(text.to_owned()));
}

fn process_single_directive(
    directive: &ScriptDirective,
    req_messages: &[crate::message::Message],
    events: &mut Vec<TokenEvent>,
    delay: &mut Duration,
) -> Result<bool, String> {
    if let Some(ref substr) = directive.expect_prompt_contains {
        let prompt_text = format!("{req_messages:?}");
        if !prompt_text.contains(substr) {
            return Err(format!(
                "prompt assertion failed: expected substring '{substr}' in prompt '{prompt_text}'"
            ));
        }
    }

    if let Some(ms) = directive.delay_ms {
        *delay = Duration::from_millis(ms);
    }

    let Some(ref emit_kind) = directive.emit else {
        return Ok(false);
    };

    match emit_kind {
        DirectiveKind::Text => {
            if let Some(ref t) = directive.text {
                emit_text_chunks(t, directive.tokens_per_delta, events);
            }
            Ok(false)
        }
        DirectiveKind::Reasoning => {
            if let Some(ref t) = directive.text {
                events.push(TokenEvent::Reasoning(t.clone()));
            }
            Ok(false)
        }
        DirectiveKind::Done => {
            events.push(TokenEvent::Finish);
            Ok(true)
        }
        DirectiveKind::Fail => {
            let err_msg = directive
                .error
                .clone()
                .unwrap_or_else(|| "mock error".to_owned());
            events.push(TokenEvent::Error(err_msg));
            Ok(true)
        }
        DirectiveKind::Custom(custom) => {
            tracing::warn!("ignoring unhandled custom directive '{custom}'");
            Ok(false)
        }
    }
}

fn fetch_next_directives(
    state_arc: &Arc<Mutex<MockScriptState>>,
) -> Result<Vec<ScriptDirective>, String> {
    let slice = {
        let mut state = state_arc
            .lock()
            .map_err(|e| format!("mutex poisoned: {e}"))?;
        let start = state.cursor;
        let mut end = start;
        while let Some(d) = state.directives.get(end) {
            end = end.saturating_add(1);
            if matches!(d.emit, Some(DirectiveKind::Done | DirectiveKind::Fail)) {
                break;
            }
        }
        state.cursor = end;
        state
            .directives
            .get(start..end)
            .map_or_else(Vec::new, <[ScriptDirective]>::to_vec)
    };
    Ok(slice)
}

impl InferenceBackend for MockScriptBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let state_arc = Arc::clone(&self.state);
        Box::pin(async move {
            let directives = fetch_next_directives(&state_arc)?;
            let mut events = Vec::new();
            let mut delay = Duration::ZERO;

            for directive in &directives {
                let should_break =
                    process_single_directive(directive, &req.messages, &mut events, &mut delay)?;
                if should_break {
                    break;
                }
            }

            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGenerationHandle {
                events,
                cursor: 0,
                delay,
            });
            Ok(handle)
        })
    }
}

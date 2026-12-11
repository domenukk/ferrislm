//! Deterministic mock inference backend for GPU-free testing of serving and agent protocols.
//!
//! Enforces `docs/design/application_surface.md` §15.2 and TODO L14.0b: `MockBackend` provides a deterministic
//! implementation of [`flm_serve::InferenceBackend`] that replays scripted token
//! streams from canned responses or JSONL scripts with virtual timing, prompt validation,
//! tool calling, and simulated error/cancellation injection.

#![forbid(unsafe_code)]

use std::{
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_common::GenerationConfig;
use flm_serve::{
    InferenceBackend,
    backend::{ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor},
};
use serde::{Deserialize, Serialize};

/// Default model identifier used by [`MockBackend`].
pub const DEFAULT_MODEL_NAME: &str = "flm-mock";

/// Chat template style a [`MockBackend`] declares unless overridden with
/// [`MockBackend::with_chat_template_style`].
///
/// Bailing is the style whose `<role>` markers the existing serving tests assert on; it is an
/// explicit declaration, not a detection fallback.
pub const MOCK_DEFAULT_CHAT_TEMPLATE_STYLE: ChatTemplateStyle = ChatTemplateStyle::Bailing;

/// Default mock response text when no script directives are provided.
pub const MOCK_DEFAULT_RESPONSE: &str = "Hello from Flm mock backend!";

/// Default finish reason when generation completes normally.
pub const REASON_STOP: &str = "stop";

/// Finish reason when generation is clamped by max tokens limit.
pub const REASON_LENGTH: &str = "length";

/// Finish reason when model emits tool calls.
pub const REASON_TOOL_CALLS: &str = "tool_calls";

/// Finish reason for end-of-sequence token emission.
pub const REASON_END_OF_SEQUENCE: &str = "end_of_sequence";

/// Tool call opening tag.
pub const TAG_TOOL_CALL_START: &str = "<tool_call>";

/// Tool call closing tag.
pub const TAG_TOOL_CALL_END: &str = "</tool_call>";

/// Reasoning opening tag.
pub const TAG_THINK_START: &str = "<think>";

/// Reasoning closing tag.
pub const TAG_THINK_END: &str = "</think>";

/// Error message prefix when a prompt does not contain the expected substring.
pub const ERR_PROMPT_CONTAINS_MISMATCH: &str = concat!(
    "",
    "MockBackend prompt mismatch: missing expected substring"
);

/// Error message prefix when a prompt does not match golden text.
pub const ERR_PROMPT_GOLDEN_MISMATCH: &str = concat!(
    "",
    "MockBackend prompt mismatch: does not match golden text"
);

/// Error message when mock script directives are exhausted.
pub const ERR_SCRIPT_EXHAUSTED: &str = "MockBackend script exhausted";

/// Error message when a simulated failure is triggered.
pub const ERR_SIMULATED_FAILURE: &str = "MockBackend simulated failure";

/// Error message when JSONL line parsing fails.
pub const ERR_JSONL_PARSE: &str = "MockBackend failed to parse JSONL directive";

/// Error message when reading IO fails.
pub const ERR_IO_READ: &str = "MockBackend IO read failure";

/// Fallback error message for unexpected failures.
pub const ERR_UNKNOWN: &str = "MockBackend encountered an unexpected error";

/// Minimum mock token ID offset for hash-fallback words.
pub const MOCK_TOKEN_OFFSET: u32 = 7;

/// Modulo ceiling to ensure fallback mock token IDs stay within tiny test model vocabularies (<= 256).
pub const MOCK_TOKEN_VOCAB_MODULO: u32 = 200;

fn default_done_reason() -> String {
    REASON_STOP.to_owned()
}

/// Errors produced when parsing or executing mock scripts.
#[derive(Debug, thiserror::Error)]
pub enum MockScriptError {
    /// Failed to parse a JSONL line directive.
    #[error("{ERR_JSONL_PARSE}: line {line_number}: {source}")]
    ParseError {
        /// 1-based line number in the JSONL fixture.
        line_number: usize,
        /// Underlying serde JSON error.
        #[source]
        source: serde_json::Error,
    },
    /// IO error while reading script fixture.
    #[error("{ERR_IO_READ}: {0}")]
    Io(#[from] std::io::Error),
}

/// A specific token emission directive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "emit", rename_all = "snake_case")]
pub enum EmitDirective {
    /// Emit regular text token content.
    Text {
        /// The text snippet or token to emit.
        text: String,
        /// Optional explicit token identifier.
        #[serde(default)]
        token_id: Option<u32>,
    },
    /// Emit reasoning/thinking content (e.g. `<think>` channel).
    Reasoning {
        /// The reasoning text chunk.
        text: String,
        /// Optional explicit token identifier.
        #[serde(default)]
        token_id: Option<u32>,
    },
    /// Emit a structured tool call invocation.
    ToolCall {
        /// Tool or function name.
        name: String,
        /// Serialized JSON arguments string.
        arguments: String,
        /// Optional tool call ID.
        #[serde(default)]
        id: Option<String>,
    },
    /// Emit generation statistics or usage frame.
    Stats {
        /// Number of prompt tokens processed.
        #[serde(default)]
        prompt_tokens: Option<usize>,
        /// Number of completion tokens emitted.
        #[serde(default)]
        completion_tokens: Option<usize>,
    },
    /// Complete the current generation turn.
    Done {
        /// Finish reason (e.g. `stop`, `length`, `tool_calls`).
        #[serde(default = "default_done_reason")]
        reason: String,
    },
    /// Simulate an execution failure mid-generation.
    Fail {
        /// Simulated error description.
        error: String,
    },
}

/// A single directive in a [`MockScript`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MockDirective {
    /// Require that the incoming prompt contains a specific substring.
    ExpectPromptContains {
        /// The expected substring.
        expect_prompt_contains: String,
    },
    /// Require that the incoming prompt matches golden text exactly.
    ExpectPromptGolden {
        /// The expected golden prompt text.
        expect_prompt_golden: String,
    },
    /// Add simulated virtual delay in milliseconds.
    Delay {
        /// Virtual duration in milliseconds.
        delay_ms: u64,
    },
    /// Configure tokens emitted per delta batch.
    TokensPerDelta {
        /// Batch size in tokens.
        tokens_per_delta: usize,
    },
    /// Emit a token event or signal.
    Emit(EmitDirective),
}

/// A complete deterministic script of directives.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockScript {
    directives: Vec<MockDirective>,
}

impl MockScript {
    /// Create an empty script.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            directives: Vec::new(),
        }
    }

    /// Create a script from a list of directives.
    #[must_use]
    pub const fn from_directives(directives: Vec<MockDirective>) -> Self {
        Self { directives }
    }

    /// Return a reference to the list of directives.
    #[must_use]
    pub fn directives(&self) -> &[MockDirective] {
        &self.directives
    }

    /// Parse a [`MockScript`] from JSONL text.
    ///
    /// Empty lines and lines starting with `#` or `//` are ignored as comments.
    ///
    /// # Errors
    /// Returns [`MockScriptError::ParseError`] if any line fails JSON deserialization.
    pub fn from_jsonl(input: &str) -> Result<Self, MockScriptError> {
        let mut directives = Vec::new();
        for (idx, line) in input.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
                continue;
            }
            let directive: MockDirective =
                serde_json::from_str(trimmed).map_err(|e| MockScriptError::ParseError {
                    line_number: idx + 1,
                    source: e,
                })?;
            directives.push(directive);
        }
        Ok(Self { directives })
    }

    /// Create a builder for programmatically constructing a [`MockScript`].
    #[must_use]
    pub const fn builder() -> MockScriptBuilder {
        MockScriptBuilder::new()
    }
}

/// Fluent builder for programmatically creating a [`MockScript`].
#[derive(Debug, Clone, Default)]
pub struct MockScriptBuilder {
    directives: Vec<MockDirective>,
}

impl MockScriptBuilder {
    /// Create a new empty script builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            directives: Vec::new(),
        }
    }

    /// Add a prompt substring containment check.
    #[must_use]
    pub fn expect_prompt_contains(mut self, substring: &str) -> Self {
        self.directives.push(MockDirective::ExpectPromptContains {
            expect_prompt_contains: substring.to_owned(),
        });
        self
    }

    /// Add a prompt golden text equality check.
    #[must_use]
    pub fn expect_prompt_golden(mut self, golden: &str) -> Self {
        self.directives.push(MockDirective::ExpectPromptGolden {
            expect_prompt_golden: golden.to_owned(),
        });
        self
    }

    /// Add a text emission directive.
    #[must_use]
    pub fn emit_text(mut self, text: &str) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Text {
                text: text.to_owned(),
                token_id: None,
            }));
        self
    }

    /// Add a text emission directive with an explicit token ID.
    #[must_use]
    pub fn emit_text_with_id(mut self, text: &str, token_id: u32) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Text {
                text: text.to_owned(),
                token_id: Some(token_id),
            }));
        self
    }

    /// Add a reasoning emission directive.
    #[must_use]
    pub fn emit_reasoning(mut self, text: &str) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Reasoning {
                text: text.to_owned(),
                token_id: None,
            }));
        self
    }

    /// Add a tool call emission directive.
    #[must_use]
    pub fn emit_tool_call(mut self, name: &str, arguments: &str) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::ToolCall {
                name: name.to_owned(),
                arguments: arguments.to_owned(),
                id: None,
            }));
        self
    }

    /// Add a statistics emission directive.
    #[must_use]
    pub fn emit_stats(mut self, prompt_tokens: usize, completion_tokens: usize) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Stats {
                prompt_tokens: Some(prompt_tokens),
                completion_tokens: Some(completion_tokens),
            }));
        self
    }

    /// Add a turn completion directive with finish reason.
    #[must_use]
    pub fn emit_done(mut self, reason: &str) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Done {
                reason: reason.to_owned(),
            }));
        self
    }

    /// Add a simulated failure directive.
    #[must_use]
    pub fn emit_fail(mut self, error: &str) -> Self {
        self.directives
            .push(MockDirective::Emit(EmitDirective::Fail {
                error: error.to_owned(),
            }));
        self
    }

    /// Add virtual delay in milliseconds.
    #[must_use]
    pub fn delay_ms(mut self, ms: u64) -> Self {
        self.directives.push(MockDirective::Delay { delay_ms: ms });
        self
    }

    /// Configure tokens per delta chunk.
    #[must_use]
    pub fn tokens_per_delta(mut self, count: usize) -> Self {
        self.directives.push(MockDirective::TokensPerDelta {
            tokens_per_delta: count,
        });
        self
    }

    /// Build the resulting [`MockScript`].
    #[must_use]
    pub fn build(self) -> MockScript {
        MockScript {
            directives: self.directives,
        }
    }
}

/// Loop behavior when the script reaches the end of directives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptLoopMode {
    /// Loop back to the beginning of the script.
    #[default]
    Loop,
    /// Return an error indicating the script has been exhausted.
    Exhaust,
    /// Finish normally with empty output.
    Once,
}

/// Deterministic mock backend for GPU-free testing of serving and agent protocols.
#[derive(Debug)]
pub struct MockBackend {
    model_name: String,
    directives: Arc<[MockDirective]>,
    loop_mode: ScriptLoopMode,
    cursor: Mutex<usize>,
    invocation_count: AtomicUsize,
    cancellation_count: AtomicUsize,
    simulated_delay_ms: AtomicU64,
    last_prompt: RwLock<Option<String>>,
    last_finish_reason: RwLock<Option<String>>,
    ttft: RwLock<Duration>,
    inter_token_delay: RwLock<Duration>,
    real_delay_enabled: AtomicBool,
    simulated_error: RwLock<Option<String>>,
    fail_after_tokens: AtomicUsize,
    default_config: GenerationConfig,
    constrained_decoding: AtomicBool,
    chat_template_style: ChatTemplateStyle,
    model_descriptor: ModelDescriptor,
}

impl MockBackend {
    /// Create a new [`MockBackend`] with the specified model name and default response.
    #[must_use]
    pub fn new(model_name: &str) -> Self {
        Self::with_responses(model_name, vec![MOCK_DEFAULT_RESPONSE.to_owned()])
    }

    /// Create a new [`MockBackend`] with scripted string responses.
    ///
    /// Each response string is split into words emitted as individual token chunks.
    #[must_use]
    pub fn with_responses(model_name: &str, responses: Vec<String>) -> Self {
        let mut directives = Vec::new();
        for resp in responses {
            for word in resp.split_inclusive(' ') {
                directives.push(MockDirective::Emit(EmitDirective::Text {
                    text: word.to_owned(),
                    token_id: None,
                }));
            }
            directives.push(MockDirective::Emit(EmitDirective::Done {
                reason: REASON_STOP.to_owned(),
            }));
        }

        Self {
            model_name: model_name.to_owned(),
            directives: directives.into(),
            loop_mode: ScriptLoopMode::Loop,
            cursor: Mutex::new(0),
            invocation_count: AtomicUsize::new(0),
            cancellation_count: AtomicUsize::new(0),
            simulated_delay_ms: AtomicU64::new(0),
            last_prompt: RwLock::new(None),
            last_finish_reason: RwLock::new(None),
            ttft: RwLock::new(Duration::ZERO),
            inter_token_delay: RwLock::new(Duration::ZERO),
            real_delay_enabled: AtomicBool::new(false),
            simulated_error: RwLock::new(None),
            fail_after_tokens: AtomicUsize::new(0),
            default_config: GenerationConfig::default(),
            constrained_decoding: AtomicBool::new(false),
            chat_template_style: MOCK_DEFAULT_CHAT_TEMPLATE_STYLE,
            model_descriptor: ModelDescriptor::unknown(),
        }
    }

    /// Create a new [`MockBackend`] from a [`MockScript`].
    #[must_use]
    pub fn from_script(model_name: &str, script: MockScript) -> Self {
        Self {
            model_name: model_name.to_owned(),
            directives: script.directives.into(),
            loop_mode: ScriptLoopMode::Loop,
            cursor: Mutex::new(0),
            invocation_count: AtomicUsize::new(0),
            cancellation_count: AtomicUsize::new(0),
            simulated_delay_ms: AtomicU64::new(0),
            last_prompt: RwLock::new(None),
            last_finish_reason: RwLock::new(None),
            ttft: RwLock::new(Duration::ZERO),
            inter_token_delay: RwLock::new(Duration::ZERO),
            real_delay_enabled: AtomicBool::new(false),
            simulated_error: RwLock::new(None),
            fail_after_tokens: AtomicUsize::new(0),
            default_config: GenerationConfig::default(),
            constrained_decoding: AtomicBool::new(false),
            chat_template_style: MOCK_DEFAULT_CHAT_TEMPLATE_STYLE,
            model_descriptor: ModelDescriptor::unknown(),
        }
    }

    /// Declare the chat template style this mock reports through
    /// [`InferenceBackend::chat_template_style`] (`L84.E.1`).
    #[must_use]
    pub const fn with_chat_template_style(mut self, style: ChatTemplateStyle) -> Self {
        self.chat_template_style = style;
        self
    }

    /// Declare the on-disk metadata this mock reports through
    /// [`InferenceBackend::model_descriptor`] (`L84.E.3`).
    #[must_use]
    pub fn with_model_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
        self.model_descriptor = descriptor;
        self
    }

    /// Configure whether this mock backend simulates support for constrained grammar decoding.
    #[must_use]
    pub fn with_constrained_decoding(self, enabled: bool) -> Self {
        self.constrained_decoding.store(enabled, Ordering::Relaxed);
        self
    }

    /// Set constrained decoding support dynamically.
    pub fn set_constrained_decoding(&self, enabled: bool) {
        self.constrained_decoding.store(enabled, Ordering::Relaxed);
    }

    /// Create a new [`MockBackend`] from a JSONL script string.
    ///
    /// # Errors
    /// Returns [`MockScriptError`] if any JSONL directive line is invalid.
    pub fn from_jsonl(model_name: &str, jsonl: &str) -> Result<Self, MockScriptError> {
        let script = MockScript::from_jsonl(jsonl)?;
        Ok(Self::from_script(model_name, script))
    }

    /// Configure the loop mode when directives are exhausted.
    #[must_use]
    pub const fn with_loop_mode(mut self, mode: ScriptLoopMode) -> Self {
        self.loop_mode = mode;
        self
    }

    /// Configure a virtual time-to-first-token (TTFT).
    #[must_use]
    pub fn with_ttft(self, duration: Duration) -> Self {
        match self.ttft.write() {
            Ok(mut lock) => *lock = duration,
            Err(e) => tracing::error!("failed to acquire ttft write lock: {e}"),
        }
        self
    }

    /// Configure a virtual inter-token delay.
    #[must_use]
    pub fn with_inter_token_delay(self, duration: Duration) -> Self {
        match self.inter_token_delay.write() {
            Ok(mut lock) => *lock = duration,
            Err(e) => tracing::error!("failed to acquire inter_token_delay write lock: {e}"),
        }
        self
    }

    /// Configure whether delays should actually sleep the thread (defaults to false).
    #[must_use]
    pub fn with_real_delay(self, enabled: bool) -> Self {
        self.real_delay_enabled.store(enabled, Ordering::Relaxed);
        self
    }

    /// Inject an immediate simulated error for all calls.
    #[must_use]
    pub fn with_simulated_error(self, error: &str) -> Self {
        match self.simulated_error.write() {
            Ok(mut lock) => *lock = Some(error.to_owned()),
            Err(e) => tracing::error!("failed to acquire simulated_error write lock: {e}"),
        }
        self
    }

    /// Simulate a failure after a specific number of tokens have been emitted.
    #[must_use]
    pub fn with_fail_after_tokens(self, count: usize) -> Self {
        self.fail_after_tokens.store(count, Ordering::Relaxed);
        self
    }

    /// Return total number of generation invocations.
    #[must_use]
    pub fn invocation_count(&self) -> usize {
        self.invocation_count.load(Ordering::Relaxed)
    }

    /// Return total number of cancelled requests.
    #[must_use]
    pub fn cancellation_count(&self) -> usize {
        self.cancellation_count.load(Ordering::Relaxed)
    }

    /// Return whether any request was cancelled.
    #[must_use]
    pub fn was_cancelled(&self) -> bool {
        self.cancellation_count() > 0
    }

    /// Return the current script directive execution cursor position.
    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor.lock().map_or(0, |c| *c)
    }

    /// Return total accumulated simulated delay in milliseconds.
    #[must_use]
    pub fn simulated_delay_ms(&self) -> u64 {
        self.simulated_delay_ms.load(Ordering::Relaxed)
    }

    /// Return the prompt from the most recent generation invocation.
    #[must_use]
    pub fn last_prompt(&self) -> Option<String> {
        match self.last_prompt.read() {
            Ok(guard) => guard.clone(),
            Err(e) => {
                tracing::error!("failed to acquire last_prompt read lock: {e}");
                None
            }
        }
    }

    /// Return the finish reason from the most recent generation invocation.
    #[must_use]
    pub fn last_finish_reason(&self) -> Option<String> {
        match self.last_finish_reason.read() {
            Ok(guard) => guard.clone(),
            Err(e) => {
                tracing::error!("failed to acquire last_finish_reason read lock: {e}");
                None
            }
        }
    }

    /// Reset internal counters, cursor position, and recorded prompt state.
    pub fn reset(&self) {
        match self.cursor.lock() {
            Ok(mut cur) => *cur = 0,
            Err(e) => tracing::error!("failed to acquire cursor lock on reset: {e}"),
        }
        self.invocation_count.store(0, Ordering::Relaxed);
        self.cancellation_count.store(0, Ordering::Relaxed);
        self.simulated_delay_ms.store(0, Ordering::Relaxed);
        match self.last_prompt.write() {
            Ok(mut lp) => *lp = None,
            Err(e) => tracing::error!("failed to acquire last_prompt write lock on reset: {e}"),
        }
        match self.last_finish_reason.write() {
            Ok(mut lfr) => *lfr = None,
            Err(e) => {
                tracing::error!("failed to acquire last_finish_reason write lock on reset: {e}");
            }
        }
        match self.simulated_error.write() {
            Ok(mut err) => *err = None,
            Err(e) => {
                tracing::error!("failed to acquire simulated_error write lock on reset: {e}");
            }
        }
        self.fail_after_tokens.store(0, Ordering::Relaxed);
    }

    fn apply_ttft(&self) {
        match self.ttft.read() {
            Ok(ttft_lock) => {
                let ttft_dur = *ttft_lock;
                if !ttft_dur.is_zero() {
                    let ms = match u64::try_from(ttft_dur.as_millis()) {
                        Ok(v) => v,
                        Err(e) => {
                            tracing::error!("ttft duration millis exceeds u64 limit: {e}");
                            u64::MAX
                        }
                    };
                    self.simulated_delay_ms.fetch_add(ms, Ordering::Relaxed);
                    if self.real_delay_enabled.load(Ordering::Relaxed) {
                        std::thread::sleep(ttft_dur);
                    }
                }
            }
            Err(e) => tracing::error!("failed to acquire ttft read lock: {e}"),
        }
    }

    fn apply_inter_token_delay(&self) {
        match self.inter_token_delay.read() {
            Ok(itd_lock) => {
                let itd = *itd_lock;
                if !itd.is_zero() {
                    let ms = match u64::try_from(itd.as_millis()) {
                        Ok(v) => v,
                        Err(e) => {
                            tracing::error!("inter_token_delay millis exceeds u64 limit: {e}");
                            u64::MAX
                        }
                    };
                    self.simulated_delay_ms.fetch_add(ms, Ordering::Relaxed);
                    if self.real_delay_enabled.load(Ordering::Relaxed) {
                        std::thread::sleep(itd);
                    }
                }
            }
            Err(e) => tracing::error!("failed to acquire inter_token_delay read lock: {e}"),
        }
    }

    fn next_directive_for_turn(
        &self,
        emitted_tokens: usize,
        accumulated: &str,
    ) -> Result<Option<MockDirective>, String> {
        let mut cursor = self
            .cursor
            .lock()
            .map_err(|e| format!("{ERR_UNKNOWN}: lock error {e}"))?;
        if self.directives.is_empty() {
            return Ok(None);
        }
        if *cursor >= self.directives.len() {
            match self.loop_mode {
                ScriptLoopMode::Loop => {
                    *cursor = 0;
                }
                ScriptLoopMode::Exhaust => {
                    if emitted_tokens > 0 || !accumulated.is_empty() {
                        return Ok(None);
                    }
                    return Err(ERR_SCRIPT_EXHAUSTED.to_owned());
                }
                ScriptLoopMode::Once => {
                    return Ok(None);
                }
            }
        }
        let directive = self.directives.get(*cursor).cloned();
        *cursor += 1;
        drop(cursor);
        Ok(directive)
    }

    fn handle_emit(
        &self,
        emit: EmitDirective,
        state: &mut StreamState<'_>,
    ) -> Result<bool, String> {
        match emit {
            EmitDirective::Text { text, token_id }
            | EmitDirective::Reasoning { text, token_id } => {
                if state.fail_threshold > 0 && state.emitted_tokens >= state.fail_threshold {
                    return Err(format!(
                        "{ERR_SIMULATED_FAILURE}: reached failure threshold of {} tokens",
                        state.fail_threshold
                    ));
                }
                if let Some(limit) = state.max_tokens
                    && state.emitted_tokens >= limit
                {
                    REASON_LENGTH.clone_into(&mut state.finish_reason);
                    return Ok(true);
                }

                let tid = token_id.unwrap_or(state.auto_token_id);
                state.auto_token_id = state.auto_token_id.saturating_add(1);
                state.emitted_tokens += 1;
                state.accumulated.push_str(&text);

                self.apply_inter_token_delay();

                let keep_going = (state.callback)(&text, tid)?;
                if !keep_going {
                    self.cancellation_count.fetch_add(1, Ordering::Relaxed);
                    return Ok(true);
                }
                Ok(false)
            }
            EmitDirective::ToolCall {
                name,
                arguments,
                id: _,
            } => {
                let formatted = format!(
                    "{TAG_TOOL_CALL_START}{{\"name\":\"{name}\",\"arguments\":{arguments}}}{TAG_TOOL_CALL_END}"
                );
                let tid = state.auto_token_id;
                state.auto_token_id = state.auto_token_id.saturating_add(1);
                state.emitted_tokens += 1;
                state.accumulated.push_str(&formatted);
                REASON_TOOL_CALLS.clone_into(&mut state.finish_reason);
                let keep_going = (state.callback)(&formatted, tid)?;
                if !keep_going {
                    self.cancellation_count.fetch_add(1, Ordering::Relaxed);
                    return Ok(true);
                }
                Ok(false)
            }
            EmitDirective::Stats { .. } => Ok(false),
            EmitDirective::Done { reason } => {
                state.finish_reason = reason;
                Ok(true)
            }
            EmitDirective::Fail { error } => Err(error),
        }
    }

    fn try_handle_prompt_trigger(
        &self,
        prompt: &str,
        state: &mut StreamState<'_>,
    ) -> Result<bool, String> {
        let (trigger_text, reason) = if prompt.contains("trigger_think") {
            (
                "<think>Reasoning step 1.</think>The final answer is 42.",
                REASON_STOP,
            )
        } else if prompt.contains("trigger_tool_call") {
            (
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}</tool_call>",
                REASON_TOOL_CALLS,
            )
        } else {
            return Ok(false);
        };

        let cont = (state.callback)(trigger_text, 1)?;
        state.accumulated.push_str(trigger_text);
        state.emitted_tokens += 5;
        reason.clone_into(&mut state.finish_reason);
        if !cont {
            self.cancellation_count.fetch_add(1, Ordering::Relaxed);
        }
        match self.last_finish_reason.write() {
            Ok(mut lfr) => *lfr = Some(reason.to_owned()),
            Err(e) => tracing::error!("failed to acquire last_finish_reason write lock: {e}"),
        }
        Ok(true)
    }
}

struct StreamState<'a> {
    emitted_tokens: usize,
    auto_token_id: u32,
    accumulated: String,
    finish_reason: String,
    fail_threshold: usize,
    max_tokens: Option<usize>,
    callback: &'a mut dyn FnMut(&str, u32) -> Result<bool, String>,
}

impl InferenceBackend for MockBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(self.chat_template_style)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.model_descriptor.clone()
    }

    fn adapter_name(&self) -> String {
        flm_serve::names::MOCK_ADAPTER_NAME.to_owned()
    }

    fn is_mock_backend(&self) -> bool {
        true
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        let words: Vec<&str> = prompt.split_whitespace().collect();
        if words.is_empty() {
            return Ok(vec![u32::from(add_special).saturating_add(1)]);
        }
        let offset = u32::from(add_special);
        let tokens: Vec<u32> = words
            .iter()
            .map(|&w| {
                let id = match w {
                    "Hello" | "hello" | "one" => 1,
                    "world" | "World" | "two" => 2,
                    "from" | "From" | "three" => 3,
                    "llama.cpp" => 4,
                    "test" | "Test" => 5,
                    "tokenize" | "Tokenize" => 6,
                    _ => {
                        let mut h = 0u32;
                        for b in w.bytes() {
                            h = h.wrapping_mul(31).wrapping_add(u32::from(b));
                        }
                        (h % MOCK_TOKEN_VOCAB_MODULO).saturating_add(MOCK_TOKEN_OFFSET)
                    }
                };
                id.saturating_add(offset)
            })
            .collect();
        Ok(tokens)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let pieces: Vec<String> = tokens
            .iter()
            .map(|&id| match id {
                0 => "<pad>".to_owned(),
                1 => "Hello".to_owned(),
                2 => "world".to_owned(),
                3 => "from".to_owned(),
                4 => "llama.cpp".to_owned(),
                5 => "test".to_owned(),
                6 => "tokenize".to_owned(),
                _ => format!("mock_token_{id}"),
            })
            .collect();
        Ok(pieces.join(" "))
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.default_config.clone()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        _config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.invocation_count.fetch_add(1, Ordering::Relaxed);

        match self.last_prompt.write() {
            Ok(mut lp) => *lp = Some(prompt.to_owned()),
            Err(e) => tracing::error!("failed to acquire last_prompt write lock: {e}"),
        }

        match self.simulated_error.read() {
            Ok(err_lock) => {
                if let Some(err_msg) = err_lock.as_ref() {
                    return Err(err_msg.clone());
                }
            }
            Err(e) => tracing::error!("failed to acquire simulated_error read lock: {e}"),
        }

        self.apply_ttft();

        let mut state = StreamState {
            emitted_tokens: 0,
            auto_token_id: 1,
            accumulated: String::new(),
            finish_reason: REASON_STOP.to_owned(),
            fail_threshold: self.fail_after_tokens.load(Ordering::Relaxed),
            max_tokens,
            callback,
        };

        if self.try_handle_prompt_trigger(prompt, &mut state)? {
            return Ok(state.accumulated);
        }

        while let Some(directive) =
            self.next_directive_for_turn(state.emitted_tokens, &state.accumulated)?
        {
            match directive {
                MockDirective::ExpectPromptContains {
                    expect_prompt_contains,
                } => {
                    if !prompt.contains(&expect_prompt_contains) {
                        return Err(format!(
                            "{ERR_PROMPT_CONTAINS_MISMATCH}: expected {expect_prompt_contains:?} in prompt {prompt:?}"
                        ));
                    }
                }
                MockDirective::ExpectPromptGolden {
                    expect_prompt_golden,
                } => {
                    if prompt.trim() != expect_prompt_golden.trim() {
                        return Err(format!(
                            "{ERR_PROMPT_GOLDEN_MISMATCH}: expected {expect_prompt_golden:?} but found {prompt:?}"
                        ));
                    }
                }
                MockDirective::Delay { delay_ms } => {
                    self.simulated_delay_ms
                        .fetch_add(delay_ms, Ordering::Relaxed);
                    if self.real_delay_enabled.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(delay_ms));
                    }
                }
                MockDirective::TokensPerDelta { .. } => {
                    // Marker directive for chunking tests
                }
                MockDirective::Emit(emit) => {
                    let should_stop = self.handle_emit(emit, &mut state)?;
                    if should_stop {
                        break;
                    }
                }
            }
        }

        match self.last_finish_reason.write() {
            Ok(mut lfr) => *lfr = Some(state.finish_reason),
            Err(e) => tracing::error!("failed to acquire last_finish_reason write lock: {e}"),
        }

        Ok(state.accumulated)
    }

    fn has_constrained_decoding(&self) -> bool {
        self.constrained_decoding.load(Ordering::Relaxed)
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }
}

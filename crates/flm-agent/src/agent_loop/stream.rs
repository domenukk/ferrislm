#![forbid(unsafe_code)]
//! Streaming generation driver for [`AgentLoop`]: per-chunk idle watchdog clamped to the remaining
//! wall-clock budget, mid-stream cancellation, real token accounting, and degenerate text
//! repetition early-abort (`L164.B.2`, `L164.B.4`).

use std::time::Duration;

use flm_common::Instant;

use super::{
    AgentLoop, GeneratedTurn,
    budgets::{AgentStats, BudgetKind, FinishReason},
    events::AgentLoopEvent,
    ids::RunIdScope,
    repetition::{TextRepetition, TextRepetitionDetector},
};
use crate::{
    backend::{GenerationHandle, InferenceBackend, TokenEvent},
    execution_control::ExecutionControlHandle,
    message::{ContentPart, Message, Role},
    parser::{
        FunctionNameMap, HARMONY_CALL, HARMONY_RECIPIENT_PREFIX_ALT, HARMONY_RECIPIENT_PREFIX_TO,
        MalformedToolCall, TAG_DEEPSEEK_TOOL_CALL_BEGIN, TAG_DEEPSEEK_TOOL_CALL_END,
        TAG_DEEPSEEK_TOOL_SEP, TAG_GCML_INVOKE_CLOSE, TAG_GCML_INVOKE_OPEN_PREFIX,
        TAG_GEMMA4_TOOL_CALL_END, TAG_GEMMA4_TOOL_CALL_START, TAG_MINICPM_FUNC_END,
        TAG_MINICPM_FUNC_START, TAG_TOOL_ASSISTANTSP_START, TAG_TOOL_CALL_END, TAG_TOOL_CALL_START,
        TAG_TOOL_CODE_START, ToolCallParse, contains_harmony_markers, parse_harmony_outcome,
        parse_tool_calls_outcome, strip_think_tags,
    },
    provenance::TurnTaint,
};

/// Tokens charged for a streamed event that carries its sampler-selected vocabulary token ID.
const TOKENS_PER_SAMPLED_EVENT: usize = 1;

/// One pulled step of the generation stream.
enum StreamStep {
    Event(TokenEvent),
    Ended,
    IdleExpired,
    Cancelled,
}

/// Whether a stop request may still interrupt this generation.
///
/// A stop that was already in effect when the generation began was consumed by the tool phase
/// (cancelled tool → post-cancel acknowledgement, `L80.B.2`); only a stop that arrives mid-stream
/// cancels the stream (`L164.B.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopWatch {
    Armed,
    AlreadyConsumed,
}

/// Which output channel a streamed chunk belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamChannel {
    Content,
    Reasoning,
}

impl StreamChannel {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Content => "content",
            Self::Reasoning => "reasoning",
        }
    }
}

/// Live generation: the backend handle plus everything accumulated from it so far.
pub(super) struct GenerationStream<'a> {
    backend: &'a dyn InferenceBackend,
    handle: Box<dyn GenerationHandle>,
    content: String,
    reasoning: String,
    pending_tainted_emit: String,
    content_repetition: TextRepetitionDetector,
    reasoning_repetition: TextRepetitionDetector,
}

impl<'a> GenerationStream<'a> {
    pub(super) fn new(
        backend: &'a dyn InferenceBackend,
        handle: Box<dyn GenerationHandle>,
    ) -> Self {
        Self {
            backend,
            handle,
            content: String::new(),
            reasoning: String::new(),
            pending_tainted_emit: String::new(),
            content_repetition: TextRepetitionDetector::new(),
            reasoning_repetition: TextRepetitionDetector::new(),
        }
    }

    /// Accumulated `(content, reasoning)` text.
    pub(super) fn into_text(self) -> (String, String) {
        (self.content, self.reasoning)
    }

    /// Aborts the backend generation (idempotent) and returns the partial text produced so far.
    pub(super) fn abort(mut self) -> (String, String) {
        self.handle.abort();
        self.into_text()
    }

    /// Tokens consumed by an event: exactly one when the backend reports the sampled vocabulary
    /// token ID, otherwise the backend tokenizer's count for the streamed chunk.
    fn event_tokens(&self, sampled_token: Option<u32>, chunk: &str) -> Result<usize, FinishReason> {
        if sampled_token.is_some() {
            return Ok(TOKENS_PER_SAMPLED_EVENT);
        }
        self.backend.count_tokens(chunk).map_or_else(
            || {
                Err(FinishReason::Error(format!(
                    "backend cannot count tokens for a {}-byte streamed chunk",
                    chunk.len()
                )))
            },
            |count| Ok(count.get() as usize),
        )
    }
}

/// Resolves once `control` enters a stopped/killed state; never resolves while running or paused.
async fn wait_until_stopped(control: &ExecutionControlHandle) {
    loop {
        let notified = control.notified();
        tokio::pin!(notified);
        if notified.as_mut().enable() {
            continue;
        }
        if control.is_cancelled() {
            return;
        }
        notified.await;
    }
}

impl AgentLoop {
    /// Idle wait bound for the next event: the idle watchdog, clamped to the remaining wall clock
    /// (or remaining inactivity budget when [`super::AgentTimeoutMode::Inactivity`] is active).
    fn next_event_deadline(&self, start: &Instant, last_activity: &Instant) -> Duration {
        let elapsed = match self.timeout_mode {
            super::AgentTimeoutMode::WallClock => start.elapsed(),
            super::AgentTimeoutMode::Inactivity => last_activity.elapsed(),
        };
        self.stream_idle_timeout
            .min(self.budgets.wall_clock_timeout.saturating_sub(elapsed))
    }

    async fn pull_stream_step(
        &self,
        stream: &mut GenerationStream<'_>,
        start: &Instant,
        last_activity: &Instant,
        stop_watch: StopWatch,
    ) -> StreamStep {
        let control = self.registry.execution_control();
        let deadline = self.next_event_deadline(start, last_activity);
        tokio::select! {
            biased;
            () = wait_until_stopped(control), if stop_watch == StopWatch::Armed => StreamStep::Cancelled,
            timed = crate::tools::schedule::driver::timeout_future(deadline, stream.handle.next_event()) => match timed {
                Ok(Some(event)) => StreamStep::Event(event),
                Ok(None) => StreamStep::Ended,
                Err(()) => {
                    tracing::debug!(deadline_ms = deadline.as_millis(), "agent stream idle deadline elapsed");
                    StreamStep::IdleExpired
                }
            },
        }
    }

    fn flush_pending_tainted_emit<F>(
        stream: &mut GenerationStream<'_>,
        turn_taint: crate::taint::TurnTaint,
        on_event: &mut F,
    ) where
        F: FnMut(AgentLoopEvent) + Send,
    {
        if stream.pending_tainted_emit.is_empty() {
            return;
        }
        let remainder = std::mem::take(&mut stream.pending_tainted_emit);
        let sanitized = crate::quarantine::sanitize_outbound_reply(&remainder, turn_taint, None);
        if !sanitized.is_empty() {
            on_event(AgentLoopEvent::TokenChunk(sanitized));
        }
    }

    /// Pulls events until the backend finishes; any `Err` leaves the stream for the caller to abort.
    pub(super) async fn drive_generation_stream<F>(
        &self,
        stream: &mut GenerationStream<'_>,
        start: &Instant,
        last_activity: &mut Instant,
        stats: &mut AgentStats,
        turn_taint: crate::taint::TurnTaint,
        on_event: &mut F,
    ) -> Result<(), FinishReason>
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        let stop_watch = if self.registry.execution_control().is_cancelled() {
            StopWatch::AlreadyConsumed
        } else {
            StopWatch::Armed
        };
        loop {
            let event = match self
                .pull_stream_step(stream, start, last_activity, stop_watch)
                .await
            {
                StreamStep::Event(event) => event,
                StreamStep::Ended => {
                    *last_activity = Instant::now();
                    Self::flush_pending_tainted_emit(stream, turn_taint, on_event);
                    return Ok(());
                }
                StreamStep::IdleExpired => return Err(FinishReason::Timeout),
                StreamStep::Cancelled => return Err(FinishReason::Cancelled),
            };
            *last_activity = Instant::now();
            if let Some(timeout_err) = self.check_wall_clock(start, last_activity) {
                return Err(timeout_err);
            }
            let sampled_token = stream.handle.last_token_id().or_else(|| event.token_id());
            match event {
                TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
                TokenEvent::Content(chunk) => {
                    self.account_chunk(
                        stream,
                        stats,
                        sampled_token,
                        StreamChannel::Content,
                        &chunk,
                    )?;
                    stream.content.push_str(&chunk);
                    if turn_taint >= crate::taint::TurnTaint::ExternalMcp {
                        stream.pending_tainted_emit.push_str(&chunk);
                        let safe_end = crate::quarantine::split_safe_streaming_prefix(
                            &stream.pending_tainted_emit,
                        );
                        if safe_end > 0 {
                            let ready: String =
                                stream.pending_tainted_emit.drain(..safe_end).collect();
                            let sanitized = crate::quarantine::sanitize_outbound_reply(
                                &ready, turn_taint, None,
                            );
                            if !sanitized.is_empty() {
                                on_event(AgentLoopEvent::TokenChunk(sanitized));
                            }
                        }
                    } else {
                        on_event(AgentLoopEvent::TokenChunk(chunk));
                    }
                }
                TokenEvent::Reasoning(chunk) => {
                    self.account_chunk(
                        stream,
                        stats,
                        sampled_token,
                        StreamChannel::Reasoning,
                        &chunk,
                    )?;
                    stream.reasoning.push_str(&chunk);
                    on_event(AgentLoopEvent::ReasoningChunk(chunk));
                }
                TokenEvent::Finish => {
                    Self::flush_pending_tainted_emit(stream, turn_taint, on_event);
                    return Ok(());
                }
                TokenEvent::Error(err) => return Err(FinishReason::Error(err)),
            }
        }
    }

    fn account_chunk(
        &self,
        stream: &mut GenerationStream<'_>,
        stats: &mut AgentStats,
        sampled_token: Option<u32>,
        channel: StreamChannel,
        chunk: &str,
    ) -> Result<(), FinishReason> {
        let tokens = stream.event_tokens(sampled_token, chunk)?;
        stats.tokens_consumed = stats.tokens_consumed.saturating_add(tokens);
        if stats.tokens_consumed > self.budgets.token_budget {
            return Err(FinishReason::BudgetExceeded(BudgetKind::Tokens));
        }
        let repetition = match channel {
            StreamChannel::Content => {
                if is_structured_tool_call_chunk(&stream.content, chunk) {
                    let hit = stream.content_repetition.push_periodic_only(chunk);
                    stream.content_repetition.reset_word_window();
                    hit
                } else {
                    stream.content_repetition.push(chunk)
                }
            }
            StreamChannel::Reasoning => stream.reasoning_repetition.push(chunk),
        };
        if let Some(repetition) = repetition {
            if channel == StreamChannel::Content {
                stream.content.push_str(chunk);
            }
            return Err(repetition_finish(channel, repetition));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ToolCallDelimiter {
    open: &'static str,
    close: &'static str,
}

const TOOL_CALL_DELIMITERS: &[ToolCallDelimiter] = &[
    ToolCallDelimiter {
        open: TAG_TOOL_CALL_START,
        close: TAG_TOOL_CALL_END,
    },
    ToolCallDelimiter {
        open: TAG_GEMMA4_TOOL_CALL_START,
        close: TAG_GEMMA4_TOOL_CALL_END,
    },
    ToolCallDelimiter {
        open: TAG_TOOL_CODE_START,
        close: TAG_TOOL_ASSISTANTSP_START,
    },
    ToolCallDelimiter {
        open: TAG_MINICPM_FUNC_START,
        close: TAG_MINICPM_FUNC_END,
    },
    ToolCallDelimiter {
        open: TAG_DEEPSEEK_TOOL_CALL_BEGIN,
        close: TAG_DEEPSEEK_TOOL_CALL_END,
    },
    ToolCallDelimiter {
        open: HARMONY_RECIPIENT_PREFIX_TO,
        close: HARMONY_CALL,
    },
    ToolCallDelimiter {
        open: HARMONY_RECIPIENT_PREFIX_ALT,
        close: HARMONY_CALL,
    },
    ToolCallDelimiter {
        open: TAG_GCML_INVOKE_OPEN_PREFIX,
        close: TAG_GCML_INVOKE_CLOSE,
    },
    ToolCallDelimiter {
        open: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON,
        close: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
    },
];

fn is_structured_tool_call_chunk(prior_content: &str, chunk: &str) -> bool {
    let trimmed = chunk.trim();
    if TOOL_CALL_DELIMITERS.iter().any(|delim| {
        trimmed.strip_prefix(delim.open).is_some_and(|after_open| {
            after_open.find(delim.close).is_some_and(|idx| {
                after_open
                    .get(idx.saturating_add(delim.close.len())..)
                    .is_some_and(|t| t.trim().is_empty())
            })
        })
    }) {
        return true;
    }
    let last_open = TOOL_CALL_DELIMITERS
        .iter()
        .filter_map(|delim| {
            prior_content
                .rfind(delim.open)
                .map(|pos| (pos, delim.close))
        })
        .max_by_key(|&(pos, _)| pos);
    let Some((open_pos, close)) = last_open else {
        return false;
    };
    let Some(tail_after_open) = prior_content.get(open_pos..) else {
        return false;
    };
    if tail_after_open.contains(close) {
        return false;
    }
    match chunk.find(close) {
        None => true,
        Some(idx) => chunk
            .get(idx.saturating_add(close.len())..)
            .is_some_and(|rest| rest.trim().is_empty()),
    }
}

fn repetition_finish(channel: StreamChannel, repetition: TextRepetition) -> FinishReason {
    FinishReason::LoopDetected {
        details: format!(
            "degenerate {} repetition: a {}-byte unit repeated {} times",
            channel.as_str(),
            repetition.period_bytes,
            repetition.copies
        ),
    }
}

/// When [`TextRepetitionDetector`] aborts a generation step inside an unclosed `<tool_call>` tail
/// with zero completed calls, converts that partial assistant message into a [`GeneratedTurn`]
/// carrying [`MalformedToolCall::from_degenerate_repetition`] so [`AgentLoop`] feeds back a
/// `<tool_error>` corrective observation (`malformed_streak` / `MAX_MALFORMED_TOOL_CALL_RETRIES`)
/// and re-decodes instead of terminating without an answer (`L178.A.1`).
pub(super) fn try_recover_degenerate_tool_call_turn(
    step: usize,
    ids: &RunIdScope,
    messages: &mut Vec<Message>,
    turn_taint: &TurnTaint,
) -> Option<GeneratedTurn> {
    let expected_id = ids.assistant_message_id(step);
    let last_msg = messages.last()?;
    if last_msg.role != Role::Assistant || last_msg.id != expected_id {
        return None;
    }

    let mut raw_text = String::new();
    let mut reasoning = String::new();
    for part in &last_msg.content {
        match part {
            ContentPart::Text(t) => raw_text.push_str(t),
            ContentPart::Reasoning(r) => reasoning.push_str(r),
            ContentPart::ToolCall { .. } | ContentPart::ToolResult { .. } => {
                return None;
            }
        }
    }

    let stripped = strip_think_tags(&raw_text);
    let first_open = TOOL_CALL_DELIMITERS
        .iter()
        .filter_map(|delim| stripped.find(delim.open).map(|pos| (pos, *delim)))
        .min_by_key(|&(pos, _)| pos)?;

    // Require zero completed tool-call blocks anywhere in the step text.
    for delim in TOOL_CALL_DELIMITERS {
        if let Some(pos) = stripped.find(delim.open)
            && let Some(after) = stripped.get(pos.saturating_add(delim.open.len())..)
            && after.contains(delim.close)
        {
            return None;
        }
    }

    let (open_pos, delim) = first_open;
    let open_tag = delim.open;
    let mut clean_text = stripped.get(..open_pos)?.to_owned();
    if contains_harmony_markers(&clean_text) {
        clean_text = parse_harmony_outcome(&clean_text, &FunctionNameMap::new(), 0, &|idx| {
            ids.tool_call_id(step, idx)
        })
        .clean_text;
    }
    let open_slice = stripped.get(open_pos..)?;
    let unclosed_tail = stripped
        .get(open_pos.saturating_add(open_tag.len())..)?
        .trim();

    let extracted_name =
        extract_unclosed_tool_call_name(open_tag, open_slice, unclosed_tail, step, ids)
            .filter(|candidate| crate::types::is_valid_id_str(candidate));

    let malformed = MalformedToolCall::from_degenerate_repetition(extracted_name, unclosed_tail);
    let popped = messages.pop();
    debug_assert!(popped.is_some());

    if turn_taint.has_network_taint() && !clean_text.is_empty() {
        clean_text = crate::quarantine::sanitize_outbound_reply(
            &clean_text,
            turn_taint.to_lattice_taint(),
            None,
        );
    }

    Some(GeneratedTurn {
        parse: ToolCallParse {
            clean_text,
            calls: Vec::new(),
            malformed: vec![malformed],
        },
        reasoning,
    })
}

fn extract_unclosed_tool_call_name(
    open_tag: &str,
    open_slice: &str,
    unclosed_tail: &str,
    step: usize,
    ids: &RunIdScope,
) -> Option<String> {
    const GEMMA4_CALL_PREFIX: &str = "call:";
    const DEEPSEEK_FUNC_PREFIX: &str = "function";

    if open_tag == TAG_GEMMA4_TOOL_CALL_START {
        let after_call = unclosed_tail
            .strip_prefix(GEMMA4_CALL_PREFIX)
            .unwrap_or(unclosed_tail)
            .trim_start();
        let raw_name = match after_call.find('{') {
            Some(brace_idx) => after_call.get(..brace_idx),
            None => after_call.split_whitespace().next(),
        };
        let trimmed = raw_name?.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }

    if open_tag == TAG_DEEPSEEK_TOOL_CALL_BEGIN {
        let without_func = match unclosed_tail.strip_prefix(DEEPSEEK_FUNC_PREFIX) {
            Some(rest) => rest
                .strip_prefix(TAG_DEEPSEEK_TOOL_SEP)
                .unwrap_or(unclosed_tail),
            None => unclosed_tail,
        };
        let raw_name = match without_func.find(TAG_DEEPSEEK_TOOL_SEP) {
            Some(sep_idx) => without_func.get(..sep_idx),
            None => without_func.lines().next(),
        };
        let trimmed = raw_name?.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }

    if open_tag == HARMONY_RECIPIENT_PREFIX_TO || open_tag == HARMONY_RECIPIENT_PREFIX_ALT {
        let name: String = unclosed_tail
            .chars()
            .take_while(|c| {
                c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '/' || *c == '-'
            })
            .collect();
        return (!name.is_empty()).then_some(name);
    }

    let probe = parse_tool_calls_outcome(open_slice, 0, &|idx| ids.tool_call_id(step, idx));
    probe
        .calls
        .into_iter()
        .next()
        .map(|c| c.name)
        .or_else(|| probe.malformed.into_iter().next().and_then(|m| m.name))
}

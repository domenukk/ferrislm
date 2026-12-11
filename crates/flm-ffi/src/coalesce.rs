#![forbid(unsafe_code)]
//! Stream coalescing and UTF-8 boundary detokenization for Dart UI streaming.
//!
//! Flushes deltas on a 16ms cadence or sentence boundaries (`.`, `!`, `?`, `\n`)
//! to avoid UI jank (`docs/design/application_surface.md` §19.3). Handles backpressure priority by dropping
//! `Stats` first, then `Reasoning`, and NEVER `Delta` or `Done`.

use std::{collections::HashMap, time::Instant};

use flm_chat::{ChatError, ChatEvent, TurnStream};

use crate::names::{MAX_BUFFERED_BYTES, SENTENCE_TERMINATORS, TARGET_FLM_COALESCE, UI_FLUSH_MS};

/// Metric counters tracking coalescing and backpressure performance.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CoalesceMetrics {
    /// Total number of Delta batches flushed to Dart.
    pub total_flushes: usize,
    /// Total number of Stats events dropped due to backpressure.
    pub dropped_stats: usize,
    /// Total number of Reasoning events dropped due to backpressure.
    pub dropped_reasoning: usize,
}

/// Accumulator for multi-byte UTF-8 sequences split across raw LLM token boundaries.
#[derive(Debug, Default)]
pub struct Utf8Detokenizer {
    incomplete_bytes: Vec<u8>,
}

impl Utf8Detokenizer {
    /// Creates a new empty detokenizer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            incomplete_bytes: Vec::new(),
        }
    }

    /// Appends incoming bytes and extracts any complete valid UTF-8 string prefix.
    pub fn ingest(&mut self, chunk: &[u8]) -> String {
        let mut buffer = Vec::with_capacity(self.incomplete_bytes.len() + chunk.len());
        buffer.extend_from_slice(&self.incomplete_bytes);
        buffer.extend_from_slice(chunk);
        self.incomplete_bytes.clear();

        match std::str::from_utf8(&buffer) {
            Ok(valid_str) => valid_str.to_owned(),
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                let valid_part = match buffer.get(..valid_up_to) {
                    Some(s) => match std::str::from_utf8(s) {
                        Ok(v) => v.to_owned(),
                        Err(utf8_err) => {
                            tracing::trace!(target: TARGET_FLM_COALESCE, "prefix decode failed: {utf8_err:?}");
                            String::new()
                        }
                    },
                    None => String::new(),
                };
                if let Some(error_len) = err.error_len() {
                    let resume_from = valid_up_to.saturating_add(error_len);
                    if let Some(rem) = buffer.get(resume_from..) {
                        self.incomplete_bytes.extend_from_slice(rem);
                    }
                } else if let Some(rem) = buffer.get(valid_up_to..) {
                    self.incomplete_bytes.extend_from_slice(rem);
                }
                valid_part
            }
        }
    }

    /// Flushes any remaining bytes, replacing invalid sequences.
    pub fn flush_remaining(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.incomplete_bytes).into_owned();
        self.incomplete_bytes.clear();
        text
    }
}

/// Coalescer coordinating Delta and Reasoning batching, sentence boundary detection, and backpressure.
#[derive(Debug)]
pub struct StreamCoalescer {
    buffered_delta: String,
    buffered_reasoning: String,
    last_flush: Instant,
    last_reasoning_flush: Instant,
    metrics: CoalesceMetrics,
    detokenizer: Utf8Detokenizer,
}

impl Default for StreamCoalescer {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamCoalescer {
    /// Creates a new coalescer instance with default timing and metrics.
    #[must_use]
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            buffered_delta: String::new(),
            buffered_reasoning: String::new(),
            last_flush: now,
            last_reasoning_flush: now,
            metrics: CoalesceMetrics::default(),
            detokenizer: Utf8Detokenizer::new(),
        }
    }

    /// Returns a copy of the current coalescing metrics.
    #[must_use]
    pub const fn metrics(&self) -> CoalesceMetrics {
        self.metrics
    }

    /// Resets metrics and timer state.
    pub fn reset(&mut self) {
        let now = Instant::now();
        self.buffered_delta.clear();
        self.buffered_reasoning.clear();
        self.last_flush = now;
        self.last_reasoning_flush = now;
        self.metrics = CoalesceMetrics::default();
        self.detokenizer = Utf8Detokenizer::new();
    }

    fn buffer_ready_to_flush(buf: &str, last_flush: Instant) -> bool {
        if buf.is_empty() {
            return false;
        }
        if last_flush.elapsed().as_millis() >= u128::from(UI_FLUSH_MS) {
            return true;
        }
        if buf.len() >= MAX_BUFFERED_BYTES {
            return true;
        }
        let trimmed = buf.trim_end();
        SENTENCE_TERMINATORS
            .iter()
            .any(|&t| buf.ends_with(t) || (!trimmed.is_empty() && trimmed.ends_with(t)))
    }

    fn should_flush(&self) -> bool {
        Self::buffer_ready_to_flush(&self.buffered_delta, self.last_flush)
    }

    fn should_flush_reasoning(&self) -> bool {
        Self::buffer_ready_to_flush(&self.buffered_reasoning, self.last_reasoning_flush)
    }

    fn ingest_delta_text(&mut self, text: &str) {
        let valid_str = self.detokenizer.ingest(text.as_bytes());
        if !valid_str.is_empty() {
            self.buffered_delta.push_str(&valid_str);
        }
    }

    /// Appends raw token UTF-8 bytes through [`Utf8Detokenizer`], buffering complete characters
    /// while preserving trailing incomplete multi-byte UTF-8 sequences across chunks (`L177.C.1`).
    #[flutter_rust_bridge::frb(ignore)]
    pub fn ingest_delta_bytes(&mut self, chunk: &[u8]) -> Vec<ChatEvent> {
        let valid_str = self.detokenizer.ingest(chunk);
        if !valid_str.is_empty() {
            self.buffered_delta.push_str(&valid_str);
        }
        let mut out = Vec::new();
        if self.should_flush() {
            out.extend(self.flush_delta());
        }
        out
    }

    /// Flushes current buffered delta string into a [`ChatEvent::Delta`].
    pub fn flush_delta(&mut self) -> Option<ChatEvent> {
        if self.buffered_delta.is_empty() {
            return None;
        }

        let flushed_text = std::mem::take(&mut self.buffered_delta);
        self.last_flush = Instant::now();
        self.metrics.total_flushes += 1;
        Some(ChatEvent::Delta { text: flushed_text })
    }

    /// Flushes current buffered reasoning string into a [`ChatEvent::Reasoning`].
    pub fn flush_reasoning(&mut self) -> Option<ChatEvent> {
        if self.buffered_reasoning.is_empty() {
            return None;
        }
        let flushed_text = std::mem::take(&mut self.buffered_reasoning);
        self.last_reasoning_flush = Instant::now();
        self.metrics.total_flushes += 1;
        Some(ChatEvent::Reasoning { text: flushed_text })
    }

    fn flush_pending(&mut self, out: &mut Vec<ChatEvent>) {
        out.extend(self.flush_reasoning());
        out.extend(self.flush_delta());
    }

    /// Flushes any remaining bytes in the UTF-8 detokenizer and remaining buffered text.
    pub fn flush_final(&mut self) -> Option<ChatEvent> {
        let tail = self.detokenizer.flush_remaining();
        if !tail.is_empty() {
            self.buffered_delta.push_str(&tail);
        }
        self.flush_delta()
    }

    /// Processes an incoming event from the engine, applying backpressure priority.
    ///
    /// Returns an optional vector of events to immediately send to Dart.
    pub fn handle_event(&mut self, event: ChatEvent, is_sink_congested: bool) -> Vec<ChatEvent> {
        let mut out = Vec::new();
        match event {
            ChatEvent::Delta { text } => {
                out.extend(self.flush_reasoning());
                self.ingest_delta_text(&text);
                if self.should_flush() {
                    out.extend(self.flush_delta());
                }
            }
            ChatEvent::Stats(_) => {
                if is_sink_congested {
                    self.metrics.dropped_stats += 1;
                    tracing::trace!(target: TARGET_FLM_COALESCE, "dropped Stats frame under backpressure");
                } else {
                    self.flush_pending(&mut out);
                    out.push(event);
                }
            }
            ChatEvent::Reasoning { text } => {
                if is_sink_congested {
                    self.metrics.dropped_reasoning += 1;
                    tracing::trace!(target: TARGET_FLM_COALESCE, "dropped Reasoning frame under backpressure");
                } else {
                    out.extend(self.flush_delta());
                    if !text.is_empty() {
                        self.buffered_reasoning.push_str(&text);
                        if self.should_flush_reasoning() {
                            out.extend(self.flush_reasoning());
                        }
                    }
                }
            }
            ChatEvent::Done { .. }
            | ChatEvent::Error(_)
            | ChatEvent::TurnCommitted { .. }
            | ChatEvent::ToolCall { .. } => {
                out.extend(self.flush_reasoning());
                out.extend(self.flush_final());
                out.push(event);
            }
            ChatEvent::TurnStarted { .. }
            | ChatEvent::Resumed { .. }
            | ChatEvent::Queued { .. }
            | ChatEvent::ApprovalRequest { .. }
            | ChatEvent::ApprovalWithdrawn { .. }
            | ChatEvent::UserQuestionRequested { .. }
            | ChatEvent::ToolResult { .. }
            | ChatEvent::ContextCompacted { .. }
            | ChatEvent::InferenceTelemetry(_)
            | ChatEvent::Title { .. }
            | ChatEvent::AssistantDelta { .. }
            | ChatEvent::ThinkingDelta { .. }
            | ChatEvent::ConflictResolutionRequired(_)
            | ChatEvent::EventLoss { .. }
            | ChatEvent::ToolStream { .. }
            | ChatEvent::BtwStreamDelta { .. }
            | ChatEvent::OperationProgress { .. }
            | ChatEvent::TerminalBlockStarted { .. }
            | ChatEvent::TerminalOutputDelta { .. }
            | ChatEvent::TerminalBlockFinished { .. }
            | ChatEvent::ConversationSummaryUpdated { .. }
            | ChatEvent::AttentionAlert { .. }
            | ChatEvent::EnsembleTurnCreated { .. }
            | ChatEvent::EnsembleBranchUpdated { .. }
            | ChatEvent::EnsembleTurnResolved { .. }
            | ChatEvent::LivePhaseChanged(_)
            | ChatEvent::UserNotice(_) => {
                self.flush_pending(&mut out);
                out.push(event);
            }
        }
        out
    }

    /// Streams events from a [`TurnStream`] through coalescing into a sink.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the sink callback returns an error.
    pub async fn process_stream<S>(
        &mut self,
        mut stream: TurnStream,
        send_fn: S,
    ) -> Result<CoalesceMetrics, ChatError>
    where
        S: Fn(ChatEvent) -> Result<(), ChatError>,
    {
        while let Some(event) = stream.next().await {
            let events_to_emit = self.handle_event(event, false);
            for ev in events_to_emit {
                send_fn(ev)?;
            }
        }

        if let Some(final_reasoning) = self.flush_reasoning() {
            send_fn(final_reasoning)?;
        }
        if let Some(final_delta) = self.flush_final() {
            send_fn(final_delta)?;
        }

        Ok(self.metrics())
    }
}

/// Maximum permitted occurrences of any identical 5-gram in a bounded 64-token completion (`L114.D.1`).
pub const MAX_ALLOWED_FIVE_GRAM_REPEATS: usize = 2;

/// Canonical 5-gram window width used by the decode-degeneracy guard (`L114.D.1`).
pub const DEGENERACY_NGRAM_WINDOW: usize = 5;

/// Computes the maximum number of times any identical `n`-gram appears in `tokens` (`L114.D.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn max_ngram_repetitions(tokens: &[&str], n: usize) -> usize {
    if n == 0 || tokens.len() < n {
        return 0;
    }
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    let mut max_seen = 0usize;
    for window in tokens.windows(n) {
        let entry = counts.entry(window).or_insert(0);
        *entry = entry.saturating_add(1);
        if *entry > max_seen {
            max_seen = *entry;
        }
    }
    max_seen
}

/// Verifies that a bounded token sequence contains no 5-gram repeated more than
/// [`MAX_ALLOWED_FIVE_GRAM_REPEATS`] (`2`) times (`L114.D.1`).
///
/// # Errors
/// Returns a human-readable diagnostic naming the offending repetition count if exceeded.
#[flutter_rust_bridge::frb(ignore)]
pub fn verify_non_degenerate_five_gram_decode(tokens: &[&str]) -> Result<(), String> {
    let max_repeats = max_ngram_repetitions(tokens, DEGENERACY_NGRAM_WINDOW);
    if max_repeats > MAX_ALLOWED_FIVE_GRAM_REPEATS {
        return Err(format!(
            "degenerate decode detected: 5-gram repeated {max_repeats} times (max allowed is {MAX_ALLOWED_FIVE_GRAM_REPEATS})"
        ));
    }
    Ok(())
}

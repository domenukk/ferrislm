//! Automatic context shift at `max_position_embeddings`, surfaced as a per-session event (`L164.E.2`).
//!
//! When a session would step past the model's position limit, the engine drops a span of cached
//! tokens after a block of attention-sink tokens and re-rotates the retained keys in place
//! ([`crate::context_shift::shift_session_context_window`]). The shift silently changes what the
//! model can attend to, so every automatic shift is recorded as a [`ContextShiftEvent`] in the
//! session's [`ContextShiftLog`] for the serving layer to drain and report.

use flm_model::Model;

use crate::{
    context_shift::{ContextShiftReport, auto_shift_error, shift_session_context_window},
    state::SessionState,
};

/// Right shift applied to `max_position_embeddings` to size the retained attention-sink block:
/// `n_keep = max_position_embeddings / 8` (llama.cpp `n_keep` default for context shifting).
const SINK_TOKENS_SHIFT: u32 = 3;
/// Right shift applied to the non-sink span to size the discarded block: half of the tokens after
/// the sinks are dropped per shift, so shifts stay rare (llama.cpp `n_discard = n_left / 2`).
const DISCARD_FRACTION_SHIFT: u32 = 1;
/// Minimum number of attention-sink tokens retained by an automatic shift.
const MIN_SINK_TOKENS: usize = 1;
/// Tokens appended to the context by one single-token decode step.
pub const DECODE_STEP_TOKENS: usize = 1;

/// Execution path whose next step would have exceeded `max_position_embeddings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextShiftTrigger {
    /// A single-token decode step.
    Decode,
    /// A prompt prefill chunk.
    Prefill,
}

/// Token span geometry for one automatic context shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoShiftPlan {
    /// Attention-sink tokens retained at the start of the context.
    pub n_keep: usize,
    /// Tokens requested to be discarded right after the sinks.
    pub n_discard: usize,
}

impl AutoShiftPlan {
    /// Plan the shift needed before appending `incoming_tokens` at `step`, or `None` when the
    /// session still fits inside `max_position_embeddings` (`0` means the model reports no limit).
    #[must_use]
    pub fn for_append(
        max_position_embeddings: usize,
        step: usize,
        incoming_tokens: usize,
    ) -> Option<Self> {
        let max_pos = max_position_embeddings;
        if max_pos == 0 || step == 0 || step.saturating_add(incoming_tokens) <= max_pos {
            return None;
        }
        let n_keep =
            (max_pos >> SINK_TOKENS_SHIFT).clamp(MIN_SINK_TOKENS, max_pos.saturating_sub(1));
        let half_of_rest = max_pos.saturating_sub(n_keep) >> DISCARD_FRACTION_SHIFT;
        let n_discard = half_of_rest.max(incoming_tokens.min(step.saturating_sub(n_keep)));
        Some(Self { n_keep, n_discard })
    }
}

/// One automatic context shift performed on a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextShiftEvent {
    /// Path that hit the position limit.
    pub trigger: ContextShiftTrigger,
    /// Session position (`SessionState::step`) right before the shift.
    pub step_before: usize,
    /// Model position limit that forced the shift.
    pub max_position_embeddings: usize,
    /// Span actually kept and discarded by the shift.
    pub report: ContextShiftReport,
}

/// Per-session record of automatic context shifts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContextShiftLog {
    pending: Vec<ContextShiftEvent>,
    total: u64,
}

impl ContextShiftLog {
    /// Append `event` to the pending queue.
    pub fn record(&mut self, event: ContextShiftEvent) {
        self.pending.push(event);
        self.total = self.total.saturating_add(1);
    }

    /// Events not yet drained by [`Self::take_pending`].
    #[must_use]
    pub fn pending(&self) -> &[ContextShiftEvent] {
        &self.pending
    }

    /// Drain and return the pending events, oldest first.
    pub fn take_pending(&mut self) -> Vec<ContextShiftEvent> {
        std::mem::take(&mut self.pending)
    }

    /// Number of automatic shifts this session has performed, drained or not.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }
}

impl SessionState {
    /// Drain the automatic context shifts recorded since the last call (`L164.E.2`).
    pub fn take_context_shift_events(&mut self) -> Vec<ContextShiftEvent> {
        self.context_shifts.take_pending()
    }
}

/// Shift `state`'s context in place when appending `incoming_tokens` would exceed the model's
/// `max_position_embeddings`, recording the shift in [`SessionState::context_shifts`].
///
/// Returns the recorded event, or `None` when no shift was needed.
///
/// # Errors
/// Returns [`flm_common::Error`] naming the position limit when the shift cannot be performed
/// (recurrent KDA layers, inconsistent session bookkeeping, or a device failure).
pub fn shift_context_at_position_limit(
    model: &Model,
    state: &mut SessionState,
    trigger: ContextShiftTrigger,
    incoming_tokens: usize,
) -> flm_common::Result<Option<ContextShiftEvent>> {
    let max_pos = model.config.max_position_embeddings;
    let step_before = state.step;
    let Some(plan) = AutoShiftPlan::for_append(max_pos, step_before, incoming_tokens) else {
        return Ok(None);
    };
    let report = shift_session_context_window(
        state,
        model,
        Some(model.context.as_ref()),
        plan.n_keep,
        plan.n_discard,
        &[],
    )
    .map_err(|err| auto_shift_error(&err, step_before, max_pos))?;
    let event = ContextShiftEvent {
        trigger,
        step_before,
        max_position_embeddings: max_pos,
        report,
    };
    tracing::info!(
        ?trigger,
        step_before,
        max_position_embeddings = max_pos,
        n_keep = report.n_keep,
        discarded = report.actual_discard,
        new_seq_len = report.new_seq_len,
        "context shifted at max_position_embeddings"
    );
    state.context_shifts.record(event);
    Ok(Some(event))
}

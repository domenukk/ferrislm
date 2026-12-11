#![forbid(unsafe_code)]
//! Three-tier context-window budget guard (`384 B` row / `1 KiB` envelope / `8 KiB` turn batch).
//!
//! Provides store-and-pointer pagination (`L72.B.8`), semantic inbox compaction, and `#[repr(u8)]`
//! [`InboxPriorityTier`] drain ordering (`L72.B.9`).

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};

use serde::{Deserialize, Serialize};

use crate::{
    durable::{AsyncHandle, DurableInboxEntry, DurableMsgId, SubagentRunId, SubscriptionId},
    inbox::AgentInboxMessage,
    task_lease::truncate_utf8,
    tools::schedule::manage::OutputWindowCompleteness,
    types::UnixTimestampMs,
};

/// Tier 1: Maximum serialized byte size of a single `TaskSummary` row (`384 bytes`, `L72.B.8`).
pub const MAX_TASK_SUMMARY_ROW_BYTES: usize = 384;

/// Tier 2: Maximum serialized byte size of a single [`TaskTerminalEnvelope`] or compacted inbox item (`1,024 bytes`, `L72.B.8`).
pub const MAX_INBOX_EVENT_ENVELOPE_BYTES: usize = 1024;

/// Tier 3: Maximum serialized byte size of the entire `<inbox_batch>` injected per turn (`8,192 bytes`, `L72.B.8`).
pub const MAX_TURN_INBOX_BATCH_BYTES: usize = 8192;

/// Inline completeness threshold (`768 bytes`) below which [`TaskTerminalEnvelope`] uses `CompleteInline` (`L72.B.8`).
pub const INLINE_ENVELOPE_BODY_BYTES: usize = 768;

/// Head preview byte budget (`256 bytes`) inside `TruncatedWithPointer` (`L72.B.8`).
pub const TRUNCATED_HEAD_PREVIEW_BYTES: usize = 256;

/// Tail preview byte budget (`512 bytes`) inside `TruncatedWithPointer` (`L72.B.8`).
pub const TRUNCATED_TAIL_PREVIEW_BYTES: usize = 512;

/// Priority tier governing deterministic drain ordering (`(InboxPriorityTier, UnixTimestampMs, DurableMsgId)`, `L72.B.9`).
#[repr(u8)]
// NOLINT: L72.B.9 specification mandates exact P0_PreemptSteering .. P4_PeriodicAndMilestone variant identifiers
#[expect(
    non_camel_case_types,
    reason = "L72.B.9 specification mandates exact P0_PreemptSteering .. P4_PeriodicAndMilestone variant identifiers"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InboxPriorityTier {
    /// P0: Preempting steering or interrupt messages (`PeerAgentMessage { interrupt: true, .. }`).
    P0_PreemptSteering = 0,
    /// P1: Terminal completions for handles explicitly awaited in `IdleAwaitingInbox.pending_handles`.
    P1_AwaitedTerminal = 1,
    /// P2: Interactive user follow-ups or question resolutions (`UserFollowUpMessage`).
    P2_InteractiveResolution = 2,
    /// P3: Background terminal completions (`AsyncToolCompleted`, `SubagentReported`, `TimerFired`).
    P3_BackgroundTerminal = 3,
    /// P4: Periodic supervisor check-ins, coalesced event subscriptions, and intermediate milestones.
    P4_PeriodicAndMilestone = 4,
}

impl InboxPriorityTier {
    /// Alias for [`Self::P0_PreemptSteering`] used at step boundaries for mid-turn user steering (`L90.B.2`).
    // NOLINT: L90.B.2 specification mandates exact P0_UserInterrupt identifier
    #[expect(
        non_upper_case_globals,
        reason = "L90.B.2 specification mandates exact P0_UserInterrupt identifier"
    )]
    pub const P0_UserInterrupt: Self = Self::P0_PreemptSteering;
}

/// Bounded `<= 1 KiB` (`MAX_INBOX_EVENT_ENVELOPE_BYTES = 1024`) terminal envelope for a task, subagent, or timer (`L72.B.8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskTerminalEnvelope {
    /// Handle that transitioned to terminal.
    pub handle: AsyncHandle,
    /// Tool name, subagent role, or timer prompt label.
    pub label: String,
    /// True if execution failed, was cancelled, or expired its lease.
    pub is_error: bool,
    /// Total un-truncated byte count stored out-of-band (retrievable via `manage_tasks(logs)`).
    pub total_output_bytes: usize,
    /// Window completeness (`CompleteInline` when `<= 768 B` else `TruncatedWithPointer { head_preview: 256 B, tail_preview: 512 B, next_offset }`).
    pub output_window: OutputWindowCompleteness,
}

impl TaskTerminalEnvelope {
    /// Constructs a [`TaskTerminalEnvelope`] guaranteed to serialize to `<= MAX_INBOX_EVENT_ENVELOPE_BYTES` (`1,024 B`).
    #[must_use]
    pub fn from_output(handle: AsyncHandle, label: &str, is_error: bool, raw_output: &str) -> Self {
        let total_output_bytes = raw_output.len();
        let bounded_label = truncate_utf8(label, 64);
        let mut output_window = if total_output_bytes <= INLINE_ENVELOPE_BODY_BYTES {
            OutputWindowCompleteness::CompleteInline {
                body: raw_output.to_owned(),
            }
        } else {
            let head_preview = truncate_utf8(raw_output, TRUNCATED_HEAD_PREVIEW_BYTES);
            let tail_start = total_output_bytes.saturating_sub(TRUNCATED_TAIL_PREVIEW_BYTES);
            let mut valid_tail_start = tail_start;
            while valid_tail_start < total_output_bytes
                && !raw_output.is_char_boundary(valid_tail_start)
            {
                valid_tail_start += 1;
            }
            let tail_preview = raw_output[valid_tail_start..].to_owned();
            OutputWindowCompleteness::TruncatedWithPointer {
                head_preview,
                tail_preview,
                next_offset: head_preview_len(raw_output, TRUNCATED_HEAD_PREVIEW_BYTES),
            }
        };

        let mut env = Self {
            handle,
            label: bounded_label,
            is_error,
            total_output_bytes,
            output_window: output_window.clone(),
        };

        // Ensure JSON serialization of `TaskTerminalEnvelope` is strictly `<= 1,024 B`.
        while serde_json::to_string(&env).is_ok_and(|s| s.len() > MAX_INBOX_EVENT_ENVELOPE_BYTES) {
            match &mut output_window {
                OutputWindowCompleteness::CompleteInline { body } => {
                    let head_preview = truncate_utf8(body, 200);
                    let tail_preview = truncate_utf8_tail(body, 320);
                    output_window = OutputWindowCompleteness::TruncatedWithPointer {
                        next_offset: head_preview.len() as u64,
                        head_preview,
                        tail_preview,
                    };
                }
                OutputWindowCompleteness::TruncatedWithPointer {
                    head_preview,
                    tail_preview,
                    ..
                } => {
                    if tail_preview.len() > 64 {
                        *tail_preview = truncate_utf8_tail(tail_preview, tail_preview.len() - 48);
                    } else if head_preview.len() > 32 {
                        *head_preview = truncate_utf8(head_preview, head_preview.len() - 24);
                    } else {
                        break;
                    }
                }
            }
            env.output_window = output_window.clone();
        }
        env
    }
}

fn head_preview_len(raw_output: &str, max_bytes: usize) -> u64 {
    truncate_utf8(raw_output, max_bytes).len() as u64
}

fn truncate_utf8_tail(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start = start.saturating_add(1);
    }
    s.get(start..).map_or_else(String::new, str::to_owned)
}

/// JSON key of the marker object rendered when an inbox envelope fails to serialize.
const ENVELOPE_RENDER_ERROR_KEY: &str = "envelope_render_error";

/// Largest number of sample payloads kept inside a [`CoalescedSubscriptionEnvelope`].
const MAX_COALESCED_SAMPLE_PAYLOADS: usize = 3;

/// Byte budget of each sample payload inside a [`CoalescedSubscriptionEnvelope`].
const MAX_COALESCED_SAMPLE_PAYLOAD_BYTES: usize = 128;

/// Ceiling of the `trigger_count` counter inside a [`CoalescedSubscriptionEnvelope`]; bursts larger
/// than this are reported as the ceiling (and logged) rather than overflowing the `u32` field.
const MAX_COALESCED_TRIGGER_COUNT: u32 = u32::MAX;

/// Serializes an inbox envelope or message for the bounded prompt block.
///
/// These are plain data structures whose serialization cannot fail in practice; should it ever
/// fail, the error is logged and a `{"envelope_render_error":"<what>"}` marker is rendered so
/// the model still observes that an event occurred instead of an empty string.
fn render_envelope_json<T: Serialize>(value: &T, what: &'static str) -> String {
    match serde_json::to_string(value) {
        Ok(json) => json,
        Err(err) => {
            tracing::error!(
                error = %err,
                what,
                "failed to serialize inbox envelope; rendering failure marker"
            );
            format!("{{\"{ENVELOPE_RENDER_ERROR_KEY}\":\"{what}\"}}")
        }
    }
}

/// Coalesced burst envelope for multiple `EventSubscriptionTriggered` events sharing a [`SubscriptionId`] (`L72.B.9`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoalescedSubscriptionEnvelope {
    /// Subscription handle (`evt_0001`).
    pub subscription_id: SubscriptionId,
    /// Subscribed topic.
    pub topic: String,
    /// Total trigger count coalesced (`>= 1`).
    pub trigger_count: NonZeroU32,
    /// Earliest trigger timestamp (`UnixTimestampMs`).
    pub first_at: UnixTimestampMs,
    /// Latest trigger timestamp (`UnixTimestampMs`).
    pub latest_at: UnixTimestampMs,
    /// Up to 3 bounded sample payloads (`<= 128 B` each).
    pub sample_payloads: Vec<String>,
}

/// Summary of excess inbox arrivals kept `Pending` in `AgentInbox` when the turn reaches `MAX_TURN_INBOX_BATCH_BYTES` (`8,192 B`, `L72.B.8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverflowDigest {
    /// Number of compacted inbox items deferred to the next turn.
    pub count: usize,
    /// Handles or sender IDs of the deferred items.
    pub handles: Vec<String>,
}

/// A single semantically compacted, priority-sorted event inside a [`BoundedInboxBatch`] (`L72.B.8`, `L72.B.9`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactedInboxItem {
    /// Priority tier (`P0_PreemptSteering` .. `P4_PeriodicAndMilestone`).
    pub priority: InboxPriorityTier,
    /// Timestamp (`UnixTimestampMs`).
    pub created_at: UnixTimestampMs,
    /// Representative durable message ID (`msg_0001`).
    pub msg_id: DurableMsgId,
    /// Associated [`AsyncHandle`] if applicable.
    pub handle: Option<AsyncHandle>,
    /// Bounded `<= 1 KiB` terminal envelope when this item is a terminal event.
    pub terminal_envelope: Option<TaskTerminalEnvelope>,
    /// Coalesced subscription envelope when this item coalesces 1+ `EventSubscriptionTriggered` events.
    pub coalesced_subscription: Option<CoalescedSubscriptionEnvelope>,
    /// Bounded `<= 1 KiB` serialized envelope string included in `<inbox_batch>`.
    pub rendered_envelope: String,
    /// Underlying [`AgentInboxMessage`] (with payload clamped to `<= 1 KiB`).
    pub message: AgentInboxMessage,
    /// Raw durable `msg_id`s represented by this compacted item.
    pub underlying_msg_ids: Vec<DurableMsgId>,
}

/// Bounded result of `AgentInbox::drain_messages_bounded` (`<= 8,192 bytes`, `L72.B.8`, `L72.B.9`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedInboxBatch {
    /// Items delivered in this turn, sorted by `(InboxPriorityTier, UnixTimestampMs, DurableMsgId)`.
    pub items: Vec<CompactedInboxItem>,
    /// Optional overflow digest when excess items remain `Pending` for the next turn.
    pub overflow: Option<OverflowDigest>,
    /// Complete `<inbox_batch>...</inbox_batch>` block guaranteed `<= MAX_TURN_INBOX_BATCH_BYTES` (`8,192 B`).
    pub formatted_prompt_block: String,
    /// Message IDs that were superseded/dropped or drained in this batch.
    pub consumed_msg_ids: Vec<DurableMsgId>,
    /// Excess messages that exceeded `MAX_TURN_INBOX_BATCH_BYTES` (`8,192 B`) and remain `Pending` for the next turn.
    pub deferred_messages: Vec<AgentInboxMessage>,
}

/// Extracts `(Option<AsyncHandle>, is_terminal, is_milestone_or_heartbeat)` for an [`AgentInboxMessage`].
#[must_use]
pub fn classify_message_handle(msg: &AgentInboxMessage) -> (Option<AsyncHandle>, bool, bool) {
    match msg {
        AgentInboxMessage::AsyncToolCompleted { task_id, .. } => {
            (Some(AsyncHandle::Task(*task_id)), true, false)
        }
        AgentInboxMessage::SubagentReported {
            subagent_run_id, ..
        } => {
            let parsed = match SubagentRunId::parse(subagent_run_id) {
                Ok(run_id) => Some(AsyncHandle::Subagent(run_id)),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        raw_subagent_run_id = %subagent_run_id,
                        "SubagentReported carries a malformed run id; classifying without a handle"
                    );
                    None
                }
            };
            (parsed, true, false)
        }
        AgentInboxMessage::TimerFired { timer_id, .. } => {
            (Some(AsyncHandle::Timer(*timer_id)), true, false)
        }
        AgentInboxMessage::AsyncToolMilestone { task_id, .. } => {
            (Some(AsyncHandle::Task(*task_id)), false, true)
        }
        AgentInboxMessage::SubagentHeartbeat {
            subagent_run_id, ..
        } => (Some(AsyncHandle::Subagent(*subagent_run_id)), false, true),
        AgentInboxMessage::EventSubscriptionTriggered {
            subscription_id, ..
        } => (
            Some(AsyncHandle::Subscription(*subscription_id)),
            false,
            false,
        ),
        AgentInboxMessage::UserQuestionResolved { question_id, .. } => {
            (Some(AsyncHandle::Question(*question_id)), true, false)
        }
        AgentInboxMessage::IntentResultReceived { intent_id, .. } => {
            (Some(AsyncHandle::Intent(*intent_id)), true, false)
        }
        AgentInboxMessage::PeerAgentMessage { .. }
        | AgentInboxMessage::UserFollowUpMessage { .. }
        | AgentInboxMessage::SupervisorCheckInDue { .. } => (None, false, false),
    }
}

/// Performs semantic inbox compaction (`L72.B.9`), priority sorting (`L72.B.9`), and `8 KiB` turn-batch
/// budget enforcement (`L72.B.8`).
#[must_use]
pub fn compact_and_bound_inbox_records(
    records: Vec<(DurableInboxEntry, AgentInboxMessage)>,
    awaited_handles: &BTreeSet<AsyncHandle>,
) -> BoundedInboxBatch {
    let mut terminal_handles = BTreeSet::new();
    for (_rec, msg) in &records {
        if let (Some(h), true, _) = classify_message_handle(msg) {
            terminal_handles.insert(h);
        }
    }

    let mut dropped_milestone_msg_ids = Vec::new();
    let mut sub_bursts: BTreeMap<SubscriptionId, Vec<(DurableInboxEntry, String, u64, String)>> =
        BTreeMap::new();
    let mut latest_checkin: Option<(DurableInboxEntry, AgentInboxMessage, Vec<DurableMsgId>)> =
        None;
    let mut candidate_items = Vec::new();

    for (rec, msg) in records {
        let (handle_opt, is_terminal, is_milestone) = classify_message_handle(&msg);
        // Rule 1 (`L72.B.9`): Drop intermediate milestones/heartbeats if terminal event is present for `handle`.
        if is_milestone
            && let Some(h) = handle_opt
            && terminal_handles.contains(&h)
        {
            dropped_milestone_msg_ids.push(rec.msg_id);
            continue;
        }

        // Rule 2a (`L72.B.9`): Coalesce `EventSubscriptionTriggered` by `SubscriptionId`.
        if let AgentInboxMessage::EventSubscriptionTriggered {
            subscription_id,
            topic,
            triggered_at_ms,
            payload,
        } = msg
        {
            sub_bursts.entry(subscription_id).or_default().push((
                rec,
                topic,
                triggered_at_ms,
                payload,
            ));
            continue;
        }

        // Rule 2b (`L72.B.9`): Coalesce multiple `SupervisorCheckInDue` ticks into one latest digest.
        if matches!(msg, AgentInboxMessage::SupervisorCheckInDue { .. }) {
            if let Some((prev_rec, prev_msg, ids)) = &mut latest_checkin {
                ids.push(rec.msg_id.clone());
                if rec.created_at_ms >= prev_rec.created_at_ms {
                    *prev_rec = rec;
                    *prev_msg = msg;
                }
            } else {
                let id = rec.msg_id.clone();
                latest_checkin = Some((rec, msg, vec![id]));
            }
            continue;
        }

        let priority = determine_priority(&msg, handle_opt, is_terminal, awaited_handles);
        candidate_items.push(build_single_compacted_item(rec, msg, priority, handle_opt));
    }

    for (sub_id, group) in sub_bursts {
        if let Some(item) = build_coalesced_subscription_item(sub_id, group) {
            candidate_items.push(item);
        }
    }

    if let Some((rec, msg, underlying_ids)) = latest_checkin {
        let mut item =
            build_single_compacted_item(rec, msg, InboxPriorityTier::P4_PeriodicAndMilestone, None);
        item.underlying_msg_ids = underlying_ids;
        candidate_items.push(item);
    }

    // Rule 3 (`L72.B.9`): Deterministic sort by `(InboxPriorityTier, UnixTimestampMs, DurableMsgId)`.
    candidate_items.sort_by(|a, b| {
        (a.priority, a.created_at, &a.msg_id).cmp(&(b.priority, b.created_at, &b.msg_id))
    });

    pack_bounded_turn_batch(candidate_items, dropped_milestone_msg_ids)
}

fn determine_priority(
    msg: &AgentInboxMessage,
    handle_opt: Option<AsyncHandle>,
    is_terminal: bool,
    awaited_handles: &BTreeSet<AsyncHandle>,
) -> InboxPriorityTier {
    match msg {
        AgentInboxMessage::PeerAgentMessage {
            interrupt: true, ..
        }
        | AgentInboxMessage::PeerAgentMessage {
            mode: crate::mailbox::SteerMode::Interrupt | crate::mailbox::SteerMode::AfterCurrentTool,
            ..
        } => InboxPriorityTier::P0_PreemptSteering,
        AgentInboxMessage::UserFollowUpMessage { .. }
        | AgentInboxMessage::UserQuestionResolved { .. }
        | AgentInboxMessage::IntentResultReceived { .. }
        | AgentInboxMessage::PeerAgentMessage {
            interrupt: false, ..
        } => InboxPriorityTier::P2_InteractiveResolution,
        _ if is_terminal => {
            if handle_opt.is_some_and(|h| awaited_handles.contains(&h)) {
                InboxPriorityTier::P1_AwaitedTerminal
            } else {
                InboxPriorityTier::P3_BackgroundTerminal
            }
        }
        _ => InboxPriorityTier::P4_PeriodicAndMilestone,
    }
}

fn build_single_compacted_item(
    rec: DurableInboxEntry,
    mut msg: AgentInboxMessage,
    priority: InboxPriorityTier,
    handle: Option<AsyncHandle>,
) -> CompactedInboxItem {
    let mut terminal_envelope = None;
    if let Some(h) = handle {
        match &mut msg {
            AgentInboxMessage::AsyncToolCompleted {
                tool_name,
                is_error,
                output_text,
                ..
            } => {
                let env = TaskTerminalEnvelope::from_output(h, tool_name, *is_error, output_text);
                *output_text = render_envelope_json(&env.output_window, "tool output window");
                terminal_envelope = Some(env);
            }
            AgentInboxMessage::SubagentReported {
                role,
                status,
                summary,
                ..
            } => {
                let is_err = !matches!(status, crate::subagent::SubagentOutcomeStatus::Completed);
                let env = TaskTerminalEnvelope::from_output(h, role, is_err, summary);
                *summary = render_envelope_json(&env.output_window, "subagent summary window");
                terminal_envelope = Some(env);
            }
            AgentInboxMessage::TimerFired { prompt, .. } => {
                let env = TaskTerminalEnvelope::from_output(h, "timer", false, prompt);
                terminal_envelope = Some(env);
            }
            _ => {}
        }
    }

    let raw_rendered = if let Some(ref env) = terminal_envelope {
        render_envelope_json(env, "terminal envelope")
    } else {
        render_envelope_json(&msg, "inbox message")
    };
    let neutralized_rendered = crate::hardening::neutralize_chatml_delimiters(&raw_rendered);
    let sanitized_rendered = crate::prompts::sanitize_prompt_interpolation(&neutralized_rendered);
    let rendered_envelope = truncate_utf8(&sanitized_rendered, MAX_INBOX_EVENT_ENVELOPE_BYTES);
    let msg_id = rec.msg_id;
    CompactedInboxItem {
        priority,
        created_at: UnixTimestampMs::from_raw(rec.created_at_ms),
        msg_id: msg_id.clone(),
        handle,
        terminal_envelope,
        coalesced_subscription: None,
        rendered_envelope,
        message: msg,
        underlying_msg_ids: vec![msg_id],
    }
}

fn build_coalesced_subscription_item(
    subscription_id: SubscriptionId,
    group: Vec<(DurableInboxEntry, String, u64, String)>,
) -> Option<CompactedInboxItem> {
    let first = group.first()?;
    // `group` is non-empty here, so the counter is at least 1 and the timestamp fold has a seed.
    let count_u32 = match u32::try_from(group.len()) {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(
                error = %err,
                burst_len = group.len(),
                subscription_id = %subscription_id,
                "subscription burst exceeds the u32 trigger counter; clamping to the ceiling"
            );
            MAX_COALESCED_TRIGGER_COUNT
        }
    };
    let trigger_count = NonZeroU32::new(count_u32)?;
    let (first_at_ms, latest_at_ms) = group
        .iter()
        .fold((first.2, first.2), |(earliest, latest), (_, _, t, _)| {
            (earliest.min(*t), latest.max(*t))
        });
    let sample_payloads: Vec<String> = group
        .iter()
        .take(MAX_COALESCED_SAMPLE_PAYLOADS)
        .map(|(_, _, _, p)| truncate_utf8(p, MAX_COALESCED_SAMPLE_PAYLOAD_BYTES))
        .collect();
    let topic = first.1.clone();
    let msg_id = first.0.msg_id.clone();
    let created_at = UnixTimestampMs::from_raw(first.0.created_at_ms);
    let underlying_msg_ids: Vec<DurableMsgId> =
        group.into_iter().map(|(r, _, _, _)| r.msg_id).collect();

    let coalesced = CoalescedSubscriptionEnvelope {
        subscription_id,
        topic: topic.clone(),
        trigger_count,
        first_at: UnixTimestampMs::from_raw(first_at_ms),
        latest_at: UnixTimestampMs::from_raw(latest_at_ms),
        sample_payloads,
    };
    let raw_coalesced = render_envelope_json(&coalesced, "coalesced subscription envelope");
    let neutralized_coalesced = crate::hardening::neutralize_chatml_delimiters(&raw_coalesced);
    let sanitized_coalesced = crate::prompts::sanitize_prompt_interpolation(&neutralized_coalesced);
    let rendered_envelope = truncate_utf8(&sanitized_coalesced, MAX_INBOX_EVENT_ENVELOPE_BYTES);
    let message = AgentInboxMessage::EventSubscriptionTriggered {
        subscription_id,
        topic,
        triggered_at_ms: latest_at_ms,
        payload: rendered_envelope.clone(),
    };
    Some(CompactedInboxItem {
        priority: InboxPriorityTier::P4_PeriodicAndMilestone,
        created_at,
        msg_id,
        handle: Some(AsyncHandle::Subscription(subscription_id)),
        terminal_envelope: None,
        coalesced_subscription: Some(coalesced),
        rendered_envelope,
        message,
        underlying_msg_ids,
    })
}

fn pack_bounded_turn_batch(
    candidates: Vec<CompactedInboxItem>,
    mut consumed_msg_ids: Vec<DurableMsgId>,
) -> BoundedInboxBatch {
    const WRAPPER_OVERHEAD_RESERVE_BYTES: usize = 384;
    let max_items_bytes = MAX_TURN_INBOX_BATCH_BYTES.saturating_sub(WRAPPER_OVERHEAD_RESERVE_BYTES);
    let mut delivered_items = Vec::new();
    let mut deferred_messages = Vec::new();
    let mut overflow_handles = Vec::new();
    let mut overflow_count: usize = 0;
    let mut used_bytes: usize = 0;

    for item in candidates {
        let line_len = item.rendered_envelope.len().saturating_add(32);
        if overflow_count == 0
            && (delivered_items.is_empty()
                || used_bytes.saturating_add(line_len) <= max_items_bytes)
        {
            used_bytes = used_bytes.saturating_add(line_len);
            consumed_msg_ids.extend(item.underlying_msg_ids.iter().cloned());
            delivered_items.push(item);
        } else {
            overflow_count = overflow_count.saturating_add(1);
            let label = item
                .handle
                .map_or_else(|| item.msg_id.clone(), |h| h.to_string());
            if overflow_handles.len() < 16 {
                overflow_handles.push(label);
            }
            deferred_messages.push(item.message);
        }
    }

    let overflow = if overflow_count > 0 {
        Some(OverflowDigest {
            count: overflow_count,
            handles: overflow_handles,
        })
    } else {
        None
    };

    let mut fragments: Vec<String> = Vec::with_capacity(delivered_items.len().saturating_add(3));
    fragments.push("<inbox_batch>\n".to_owned());
    fragments.extend(delivered_items.iter().map(|item| {
        let safe_id =
            crate::hardening::escape_xml_attr(&crate::prompts::sanitize_prompt_interpolation(
                &crate::hardening::neutralize_chatml_delimiters(&item.msg_id),
            ));
        format!(
            "  <event priority=\"{:?}\" id=\"{safe_id}\">{}</event>\n",
            item.priority, item.rendered_envelope
        )
    }));
    if let Some(ref ov) = overflow {
        let safe_handles =
            crate::hardening::escape_xml_attr(&crate::prompts::sanitize_prompt_interpolation(
                &crate::hardening::neutralize_chatml_delimiters(&ov.handles.join(",")),
            ));
        fragments.push(format!(
            "  <overflow_digest pending_count=\"{}\" handles=\"{safe_handles}\" />\n",
            ov.count
        ));
    }
    fragments.push("</inbox_batch>".to_owned());
    let mut block = fragments.concat();
    if block.len() > MAX_TURN_INBOX_BATCH_BYTES {
        const CLOSE_SUFFIX: &str = "\n</inbox_batch>";
        let max_prefix = MAX_TURN_INBOX_BATCH_BYTES.saturating_sub(CLOSE_SUFFIX.len());
        block = format!("{}{CLOSE_SUFFIX}", truncate_utf8(&block, max_prefix));
    }

    BoundedInboxBatch {
        items: delivered_items,
        overflow,
        formatted_prompt_block: block,
        consumed_msg_ids,
        deferred_messages,
    }
}

impl crate::inbox::AgentInbox {
    /// Drains pending messages for `recipient_run_id` with semantic compaction (`L72.B.9`).
    ///
    /// Applies `#[repr(u8)]` [`InboxPriorityTier`] sorting (`L72.B.9`), `1 KiB` envelope clamping (`L72.B.8`),
    /// and `8 KiB` (`MAX_TURN_INBOX_BATCH_BYTES = 8192`) turn-batch budget enforcement (`L72.B.8`),
    /// keeping any excess messages `Pending` in `RunInboxSlot` for the next turn.
    #[must_use]
    pub fn drain_messages_bounded(
        &self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> BoundedInboxBatch {
        let awaited_handles: BTreeSet<AsyncHandle> = {
            let guard = match self.idle_sessions.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            // A run without a registered idle session awaits no handles.
            guard
                .get(recipient_run_id)
                .map_or_else(BTreeSet::new, |idle| {
                    idle.pending_handles.as_slice().iter().copied().collect()
                })
        };

        let raw_msgs = self.drain_messages(recipient_run_id, turn_id, now_ms);
        if raw_msgs.is_empty() {
            return BoundedInboxBatch {
                items: Vec::new(),
                overflow: None,
                formatted_prompt_block: String::new(),
                consumed_msg_ids: Vec::new(),
                deferred_messages: Vec::new(),
            };
        }

        let mut followups = Vec::new();
        let mut to_process = Vec::with_capacity(raw_msgs.len());
        for msg in raw_msgs {
            if matches!(msg, AgentInboxMessage::UserFollowUpMessage { .. }) {
                followups.push(msg);
            } else {
                to_process.push(msg);
            }
        }
        if !followups.is_empty() {
            let slot = self.slot_for_run(recipient_run_id);
            for f in followups {
                slot.enqueue_without_waking(f);
            }
        }
        if to_process.is_empty() {
            return BoundedInboxBatch {
                items: Vec::new(),
                overflow: None,
                formatted_prompt_block: String::new(),
                consumed_msg_ids: Vec::new(),
                deferred_messages: Vec::new(),
            };
        }

        let mut records = Vec::with_capacity(to_process.len());
        for (idx, msg) in to_process.into_iter().enumerate() {
            let seq = idx as u64 + 1;
            let rec = DurableInboxEntry {
                msg_id: format!("msg_{seq:06}"),
                recipient_run_id: recipient_run_id.to_owned(),
                payload: msg.to_durable_payload(),
                state: crate::durable::InboxDeliveryState::Pending,
                created_at_ms: now_ms.saturating_add(seq),
            };
            records.push((rec, msg));
        }

        let batch = compact_and_bound_inbox_records(records, &awaited_handles);
        if !batch.deferred_messages.is_empty() {
            let slot = self.slot_for_run(recipient_run_id);
            for deferred in &batch.deferred_messages {
                slot.enqueue_without_waking(deferred.clone());
            }
        }
        batch
    }

    /// Returns the number of queued messages currently pending for `run_id`.
    ///
    /// The count is the `u64` slot counter (`InboxActivitySnapshot::queued_messages`) returned as-is.
    #[must_use]
    pub fn pending_count(&self, run_id: &str) -> u64 {
        self.slot_for_run(run_id)
            .activity_snapshot()
            .queued_messages
    }

    /// Delivers a `P0_UserInterrupt` mid-turn user steering message (`mode`: `"interrupt"` or `"after_current_tool"`)
    /// into `recipient_run_id`'s `RunInboxSlot` (`L90.B.2`).
    #[must_use]
    pub fn deliver_user_steer(
        &self,
        recipient_run_id: &str,
        mode: &str,
        content: impl Into<String>,
        now_ms: u64,
    ) -> DurableMsgId {
        let steer_mode = match mode.parse::<crate::mailbox::SteerMode>() {
            Ok(sm) => sm,
            Err(e) => {
                tracing::warn!(
                    target: "flm_agent::inbox",
                    mode = %mode,
                    error = %e,
                    "unknown steer mode; falling back to default next-turn mode"
                );
                crate::mailbox::SteerMode::NextTurn
            }
        };
        self.deliver(
            recipient_run_id,
            AgentInboxMessage::PeerAgentMessage {
                sender_id: "user".to_owned(),
                sender_model_id: mode.to_owned(),
                mode: steer_mode,
                interrupt: steer_mode.is_interrupt(),
                content: content.into(),
            },
            now_ms,
        )
    }

    /// Polls `recipient_run_id`'s `RunInboxSlot` at a tool wave step boundary and drains all
    /// `InboxPriorityTier::P0_UserInterrupt` (`P0_PreemptSteering`) steering messages while preserving
    /// any lower-priority (`P1..P4`) messages in FIFO order (`L90.B.2`).
    #[must_use]
    pub fn drain_p0_steering_messages(
        &self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> Vec<AgentInboxMessage> {
        if recipient_run_id.is_empty() || self.pending_count(recipient_run_id) == 0 {
            return Vec::new();
        }
        let raw_msgs = self.drain_messages(recipient_run_id, turn_id, now_ms);
        if raw_msgs.is_empty() {
            return Vec::new();
        }
        let empty_awaited = BTreeSet::new();
        let mut p0_msgs = Vec::new();
        let mut remaining = Vec::new();
        for msg in raw_msgs {
            if determine_priority(&msg, None, false, &empty_awaited)
                == InboxPriorityTier::P0_UserInterrupt
            {
                p0_msgs.push(msg);
            } else {
                remaining.push(msg);
            }
        }
        if !remaining.is_empty() {
            let slot = self.slot_for_run(recipient_run_id);
            for deferred in remaining {
                slot.enqueue_without_waking(deferred);
            }
        }
        p0_msgs
    }

    /// Immediately drains the next queued [`AgentInboxMessage::UserFollowUpMessage`] for `recipient_run_id`
    /// before transitioning to `Idle`, preserving all other pending inbox messages in FIFO order (`L90.B.1`).
    #[must_use]
    pub fn drain_next_user_followup(
        &self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> Option<AgentInboxMessage> {
        if recipient_run_id.is_empty() || self.pending_count(recipient_run_id) == 0 {
            return None;
        }
        let raw_msgs = self.drain_messages(recipient_run_id, turn_id, now_ms);
        if raw_msgs.is_empty() {
            return None;
        }
        let mut found: Option<AgentInboxMessage> = None;
        let mut remaining = Vec::new();
        for msg in raw_msgs {
            if found.is_none() && matches!(msg, AgentInboxMessage::UserFollowUpMessage { .. }) {
                found = Some(msg);
            } else {
                remaining.push(msg);
            }
        }
        if !remaining.is_empty() {
            let slot = self.slot_for_run(recipient_run_id);
            for deferred in remaining {
                slot.enqueue_without_waking(deferred);
            }
        }
        found
    }
}

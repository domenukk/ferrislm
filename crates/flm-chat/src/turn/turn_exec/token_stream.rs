//! Token streaming event loop, latency recording, and parser dispatch (`Track L113.B.2`).

use std::time::Instant;

use flm_agent::{CancellationToken, GenerationHandle, StreamingToolParser, TokenEvent};
use tokio::sync::mpsc;

use super::{
    STREAM_IDLE_WATCHDOG_SECS, StepToolCallIds, TurnContext, TurnRuntimeState, send_and_record,
    turn_exec_tail::{
        active_turn_tool_specs, emit_live_phase, forward_remote_transport_status,
        process_stream_events,
    },
};
use crate::{error::ChatError, events::ChatEvent, run::RunStatus, turn_control::TurnControl};

enum NextTokenSelectOutcome {
    Cancelled,
    StreamClosed,
    IdleTimeout,
    Event(Option<TokenEvent>),
}

pub(crate) struct StreamStepConfig<'a> {
    pub(crate) parser_dialect: flm_agent::ParserDialect,
    pub(crate) initial_thinking: bool,
    pub(crate) active_model_id: &'a str,
    pub(crate) step_handoff_key: &'a str,
    pub(crate) assistant_step_ordinal: usize,
}

pub(crate) async fn stream_token_loop(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    handle: &mut dyn GenerationHandle,
    cancel_token: &CancellationToken,
    mut control_rx: Option<&mut mpsc::Receiver<TurnControl>>,
    step_cfg: StreamStepConfig<'_>,
    remote_status_rx: &mut tokio::sync::broadcast::Receiver<
        crate::remote_transport::live_stream::RemoteTransportStatusEvent,
    >,
) -> bool {
    let call_index = state.metrics.tool_invocations as usize;
    let step_start_tokens = state.metrics.generated_tokens;
    state.step_tool_ids = Some(StepToolCallIds::for_step(call_index));
    // Registered names let the parser hold back an ambiguous prefix (`file` of `file_write`)
    // until the name is complete, so the first live tool card already shows the full name.
    let tool_names = active_turn_tool_specs(
        ctx,
        &state.tree,
        &ctx.app.tools_for_conversation(ctx.conv_id),
    )
    .into_iter()
    .map(|spec| spec.name.as_str().to_owned())
    .collect();
    let mut parser = StreamingToolParser::new()
        .with_dialect(step_cfg.parser_dialect)
        .with_call_index(call_index)
        .with_registered_tool_names(tool_names)
        .with_initial_thinking(step_cfg.initial_thinking);
    let mut initial_thinking_open = step_cfg.initial_thinking;
    let mut content_repetition = flm_agent::agent_loop::TextRepetitionDetector::new();
    let mut reasoning_repetition = flm_agent::agent_loop::TextRepetitionDetector::new();
    let mut buffering_tool_announced: Option<String> = None;
    // Set when a repetition detector stops the step before `Finish`.
    let mut cut_by_repetition = false;

    loop {
        let idle_sleep =
            tokio::time::sleep(std::time::Duration::from_secs(STREAM_IDLE_WATCHDOG_SECS));
        tokio::pin!(idle_sleep);
        let mut next_ev_fut = handle.next_event();
        let outcome = loop {
            tokio::select! {
                biased;
                () = cancel_token.cancelled() => break NextTokenSelectOutcome::Cancelled,
                () = ctx.stream_tx.closed() => break NextTokenSelectOutcome::StreamClosed,
                Ok(status_ev) = remote_status_rx.recv() => {
                    forward_remote_transport_status(ctx, step_cfg.active_model_id, status_ev).await;
                }
                ctrl = super::turn_exec_tail::poll_turn_control_rx(&mut control_rx) => {
                    if !super::turn_exec_tail::handle_in_flight_control_message(
                        ctx,
                        cancel_token,
                        ctrl,
                    )
                    .await
                    {
                        break NextTokenSelectOutcome::Cancelled;
                    }
                }
                () = &mut idle_sleep => break NextTokenSelectOutcome::IdleTimeout,
                event_opt = &mut next_ev_fut => break NextTokenSelectOutcome::Event(event_opt),
            }
        };
        drop(next_ev_fut);
        let event_opt = match outcome {
            NextTokenSelectOutcome::Cancelled => {
                handle.abort();
                state.metrics.cancelled = true;
                break;
            }
            NextTokenSelectOutcome::StreamClosed => {
                cancel_token.cancel();
                handle.abort();
                state.metrics.cancelled = true;
                break;
            }
            NextTokenSelectOutcome::IdleTimeout => {
                let details =
                    format!("stream idle watchdog expired after {STREAM_IDLE_WATCHDOG_SECS}s");
                tracing::warn!(conv_id = %ctx.conv_id, turn_id = %ctx.turn_id, timeout_secs = STREAM_IDLE_WATCHDOG_SECS, "{details}");
                cancel_token.cancel();
                handle.abort();
                state.metrics.cancelled = true;
                let err_ev = ChatEvent::Error(ChatError::BackendError { details });
                if let Err(e) = state.tree.apply_event_to_active_message(&err_ev) {
                    tracing::warn!("failed to apply stream idle timeout error event: {e}");
                }
                send_and_record(
                    &err_ev,
                    ctx.conv_id,
                    ctx.turn_id,
                    ctx.stream_tx,
                    &mut state.metrics.recorded_events,
                )
                .await;
                break;
            }
            NextTokenSelectOutcome::Event(opt) => opt,
        };
        let Some(token_ev) = event_opt else {
            break;
        };
        let is_finish = matches!(token_ev, TokenEvent::Finish);
        let sampled_token = handle.last_token_id().or_else(|| token_ev.token_id());
        if initial_thinking_open
            && matches!(token_ev, TokenEvent::Reasoning(_))
            && state.metrics.accumulated_full_text.is_empty()
        {
            initial_thinking_open = false;
            let close_tag = parser.dialect().thinking_close_delimiter();
            let close_delimiter = if close_tag.is_empty() {
                flm_agent::TAG_THINK_END
            } else {
                close_tag
            };
            drop(parser.push(close_delimiter));
        }

        if let Some(should_exit) = handle_token_event(
            ctx,
            state,
            (&mut parser, &mut buffering_tool_announced),
            (&mut content_repetition, &mut reasoning_repetition),
            step_cfg.active_model_id,
            sampled_token,
            token_ev,
        )
        .await
        {
            if !is_finish {
                cut_by_repetition = should_exit;
                handle.abort();
            }
            if !should_exit {
                return false;
            }
            break;
        }
    }

    // The tail of a step stopped by a repetition detector is degenerate: flushing the parser would
    // surface a tool call the repetition interrupted, so it is dropped instead.
    if !cut_by_repetition {
        let remaining_stream_events = parser.finish();
        process_stream_events(ctx, state, remaining_stream_events).await;
        if !state.metrics.accumulated_full_text.is_empty()
            && let Some(cursor_id) = state.tree.cursor.clone()
        {
            let step_tokens = state
                .metrics
                .generated_tokens
                .saturating_sub(step_start_tokens) as usize;
            state.tree.record_assistant_step_raw(
                &cursor_id,
                step_cfg.assistant_step_ordinal,
                flm_agent::AssistantRaw::new(
                    state.metrics.accumulated_full_text.clone(),
                    step_tokens,
                ),
            );
        }
    }
    if let Some(provider_meta) =
        flm_agent::types::take_step_provider_meta(step_cfg.step_handoff_key)
        && !provider_meta.is_empty()
        && let Some(cursor_id) = state.tree.cursor.clone()
    {
        state.tree.record_provider_step_meta(
            &cursor_id,
            step_cfg.assistant_step_ordinal,
            provider_meta.clone(),
        );
        if step_cfg.assistant_step_ordinal == 0
            && let Some(node) = state.tree.nodes.get_mut(&cursor_id)
        {
            node.message.meta.provider_reasoning_meta = Some(Box::new(provider_meta.clone()));
        }
        flm_agent::types::record_message_provider_meta(&cursor_id, provider_meta);
    }
    if let Some(ref mut buf) = state.commit_buffer {
        match buf.flush_all().await {
            Ok(flushed) => {
                tracing::trace!(flushed, "flushed remaining commit buffer at step end");
            }
            Err(err) => {
                tracing::warn!(
                    conv_id = %ctx.conv_id,
                    turn_id = %ctx.turn_id,
                    error = %err,
                    "failed flushing remaining commit buffer at end of stream_token_loop"
                );
            }
        }
    }
    if state
        .metrics
        .recorded_events
        .iter()
        .any(|r| matches!(r.event, ChatEvent::ToolCall { .. }))
    {
        super::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
    }
    true
}

async fn record_token_metrics(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    active_model_id: &str,
    sampled_token: Option<u32>,
    chunk: &str,
) {
    let is_first = state.metrics.first_token_time.is_none();
    if is_first {
        state.metrics.first_token_time = Some(Instant::now());
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        state
            .metrics
            .maybe_capture_backend_ttft_breakdown(ctx.conv_id.as_str(), active_model_id);
    }
    let token_delta = if sampled_token.is_some() {
        1_u32
    } else {
        ctx.app.backend.count_tokens(chunk).map_or_else(
            || {
                let words = chunk
                    .split_whitespace()
                    .count()
                    .max(usize::from(!chunk.is_empty()));
                u32::try_from(words).unwrap_or(1)
            },
            |tc| tc.get().max(1),
        )
    };
    state.metrics.generated_tokens = state.metrics.generated_tokens.saturating_add(token_delta);
    if is_first || state.metrics.generated_tokens.is_multiple_of(16) {
        let elapsed_secs = state
            .metrics
            .first_token_time
            .map_or(0.0, |t| t.elapsed().as_secs_f32());
        let tps = if elapsed_secs > 0.01 {
            let gen_f32 = u16::try_from(state.metrics.generated_tokens)
                .map_or_else(|_err| f32::from(u16::MAX), f32::from);
            gen_f32 / elapsed_secs
        } else {
            0.0
        };
        emit_live_phase(
            ctx,
            active_model_id,
            crate::nerd_stats::LiveInferencePhase::DecodingTokens {
                generated_tokens: state.metrics.generated_tokens,
                tokens_per_sec: tps,
            },
        )
        .await;
    }
    if let Some(r_id) = ctx.run_id {
        ctx.app
            .run_registry
            .update_status(r_id, RunStatus::Running)
            .await;
    }
}

const TAG_FUNCTION_EQ_OPEN: &str = "<function=";
const TAG_FUNCTION_SPACE_OPEN: &str = "<function ";
const GEMMA4_CALL_PREFIX: &str = "call:";
const DEEPSEEK_FUNC_PREFIX: &str = "function";
const HARMONY_FUNCTIONS_PREFIX: &str = "functions.";
const ATTR_NAME_PREFIX: &str = "name=";
const JSON_KEYS_TOOL_NAME: &[&str] = &["\"name\"", "\"tool_name\""];

const UNCLOSED_TOOL_OPENERS: &[&str] = &[
    flm_agent::parser::TAG_TOOL_CALL_START,
    flm_agent::parser::dialects::TAG_GEMMA4_TOOL_CALL_START,
    flm_agent::parser::dialects::TAG_DEEPSEEK_TOOL_CALL_BEGIN,
    flm_agent::parser::dialects::TAG_TOOL_CODE_START,
    TAG_FUNCTION_EQ_OPEN,
    TAG_FUNCTION_SPACE_OPEN,
    flm_agent::parser::dialects::TAG_MINISTRAL_TOOL_CALLS,
    flm_agent::parser::HARMONY_RECIPIENT_PREFIX_TO,
    flm_agent::parser::HARMONY_RECIPIENT_PREFIX_ALT,
    flm_agent::parser::TAG_GCML_INVOKE_OPEN_PREFIX,
    flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON,
];

const UNCLOSED_TOOL_CLOSERS: &[&str] = &[
    flm_agent::parser::TAG_TOOL_CALL_END,
    flm_agent::parser::dialects::TAG_GEMMA4_TOOL_CALL_END,
    flm_agent::parser::dialects::TAG_DEEPSEEK_TOOL_CALL_END,
    flm_agent::parser::dialects::TAG_TOOL_ASSISTANTSP_START,
    flm_agent::parser::TAG_MINICPM_FUNC_END,
    flm_agent::parser::HARMONY_CALL,
    flm_agent::parser::TAG_GCML_INVOKE_CLOSE,
    flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
];

fn last_closed_think_end(text: &str) -> usize {
    flm_agent::parser::CLOSING_THINK_TAGS
        .iter()
        .filter_map(|tag| text.rfind(tag).map(|idx| idx.saturating_add(tag.len())))
        .fold(0usize, usize::max)
}

fn completed_ministral_block_end(text: &str, open_pos: usize) -> Option<usize> {
    let tag = flm_agent::parser::dialects::TAG_MINISTRAL_TOOL_CALLS;
    let after_tag_start = open_pos.saturating_add(tag.len());
    let rest = text.get(after_tag_start..)?;
    let arr_end = flm_agent::parser::dialects::find_balanced_json_array_end(rest)?;
    Some(after_tag_start.saturating_add(arr_end))
}

fn last_completed_ministral_end(text: &str) -> Option<usize> {
    let tag = flm_agent::parser::dialects::TAG_MINISTRAL_TOOL_CALLS;
    let mut cursor = 0usize;
    let mut last_end = None;
    while let Some(rel) = text.get(cursor..).and_then(|s| s.find(tag)) {
        let open_pos = cursor.saturating_add(rel);
        if let Some(end) = completed_ministral_block_end(text, open_pos) {
            last_end = Some(end);
            cursor = end;
        } else {
            break;
        }
    }
    last_end
}

fn find_unclosed_tool_call_opener(text: &str) -> Option<(usize, &'static str)> {
    let mut search_from = UNCLOSED_TOOL_CLOSERS
        .iter()
        .chain(flm_agent::parser::CLOSING_THINK_TAGS.iter())
        .filter_map(|closer| {
            text.rfind(closer)
                .map(|idx| idx.saturating_add(closer.len()))
        })
        .fold(0usize, usize::max);

    loop {
        let suffix = text.get(search_from..)?;
        let (pos, opener) = UNCLOSED_TOOL_OPENERS
            .iter()
            .filter_map(|&op| {
                suffix
                    .find(op)
                    .map(|rel| (search_from.saturating_add(rel), op))
            })
            .min_by_key(|&(p, _)| p)?;
        if opener == flm_agent::parser::dialects::TAG_MINISTRAL_TOOL_CALLS
            && let Some(end) = completed_ministral_block_end(text, pos)
        {
            search_from = end;
            continue;
        }
        return Some((pos, opener));
    }
}

fn extract_json_tool_name(src: &str) -> Option<&str> {
    for &key in JSON_KEYS_TOOL_NAME {
        if let Some(key_pos) = src.find(key)
            && let Some(after_key) = src.get(key_pos.saturating_add(key.len())..)
        {
            let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();
            let quoted = after_colon.strip_prefix('"')?;
            let end_q = quoted.find('"')?;
            return quoted.get(..end_q);
        }
    }
    None
}

fn extract_candidate_tool_name(opener: &str, unclosed_slice: &str) -> Option<String> {
    if opener == flm_agent::parser::TAG_GCML_INVOKE_OPEN_PREFIX {
        return flm_agent::parser::extract_gcml_candidate_name(unclosed_slice).filter(
            |candidate| !candidate.is_empty() && flm_agent::types::is_valid_tool_name(candidate),
        );
    }
    let after_open = unclosed_slice.get(opener.len()..)?.trim_start();
    let raw_candidate: Option<&str> = if opener == flm_agent::parser::HARMONY_RECIPIENT_PREFIX_TO
        || opener == flm_agent::parser::HARMONY_RECIPIENT_PREFIX_ALT
    {
        let body = match after_open.strip_prefix(HARMONY_FUNCTIONS_PREFIX) {
            Some(rest) => rest,
            None => after_open,
        };
        let end = body
            .find(|c: char| {
                !(c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '/' || c == '-')
            })
            .unwrap_or(body.len());
        body.get(..end)
    } else if opener == flm_agent::parser::dialects::TAG_GEMMA4_TOOL_CALL_START {
        let body = match after_open.strip_prefix(GEMMA4_CALL_PREFIX) {
            Some(rest) => rest.trim_start(),
            None => after_open,
        };
        match body.find(|c: char| c == '{' || c.is_whitespace()) {
            Some(idx) => body.get(..idx),
            None => Some(body),
        }
    } else if opener == flm_agent::parser::dialects::TAG_DEEPSEEK_TOOL_CALL_BEGIN {
        let sep = flm_agent::parser::dialects::TAG_DEEPSEEK_TOOL_SEP;
        let body = match after_open.strip_prefix(DEEPSEEK_FUNC_PREFIX) {
            Some(rest) => match rest.strip_prefix(sep) {
                Some(inner) => inner,
                None => after_open,
            },
            None => after_open,
        };
        match body.find(sep) {
            Some(idx) => body.get(..idx),
            None => body.lines().next(),
        }
    } else if opener == TAG_FUNCTION_EQ_OPEN || after_open.starts_with(TAG_FUNCTION_EQ_OPEN) {
        let rest = match after_open.strip_prefix(TAG_FUNCTION_EQ_OPEN) {
            Some(r) => r,
            None => after_open,
        };
        let span = match rest.find(|c: char| c == '>' || c.is_whitespace()) {
            Some(idx) => rest.get(..idx),
            None => Some(rest),
        };
        span.map(|s| s.trim_matches(|c| c == '"' || c == '\''))
    } else if opener == TAG_FUNCTION_SPACE_OPEN || after_open.starts_with(TAG_FUNCTION_SPACE_OPEN) {
        after_open.find(ATTR_NAME_PREFIX).and_then(|pos| {
            let val = after_open
                .get(pos.saturating_add(ATTR_NAME_PREFIX.len())..)?
                .trim_start();
            if let Some(quoted) = val.strip_prefix('"') {
                quoted.get(..quoted.find('"')?)
            } else if let Some(quoted) = val.strip_prefix('\'') {
                quoted.get(..quoted.find('\'')?)
            } else {
                match val.find(|c: char| c == '>' || c.is_whitespace()) {
                    Some(idx) => val.get(..idx),
                    None => Some(val),
                }
            }
        })
    } else if after_open.starts_with('{')
        || after_open.starts_with('[')
        || opener == flm_agent::parser::dialects::TAG_MINISTRAL_TOOL_CALLS
        || opener == flm_agent::parser::dialects::TAG_TOOL_CODE_START
        || opener
            == flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON
    {
        extract_json_tool_name(after_open)
    } else {
        match after_open.find(|c: char| matches!(c, '<' | '{' | '[') || c.is_whitespace()) {
            Some(idx) => after_open.get(..idx),
            None => Some(after_open),
        }
    };
    raw_candidate
        .map(str::trim)
        .filter(|candidate| {
            !candidate.is_empty() && flm_agent::types::is_valid_tool_name(candidate)
        })
        .map(ToOwned::to_owned)
}

fn try_recover_unclosed_tool_call_repetition(state: &mut TurnRuntimeState) -> bool {
    let Some((open_pos, opener)) =
        find_unclosed_tool_call_opener(&state.metrics.accumulated_full_text)
    else {
        return false;
    };
    let Some(unclosed_slice) = state.metrics.accumulated_full_text.get(open_pos..) else {
        return false;
    };
    let mut tool_name = extract_candidate_tool_name(opener, unclosed_slice);
    let call_offset = state.metrics.tool_invocations as usize;
    let mut surviving_ids = std::collections::HashSet::new();
    if let Some(kept_prefix) = state.metrics.accumulated_full_text.get(..open_pos)
        && !kept_prefix.is_empty()
    {
        let prefix_outcome =
            flm_agent::parser::parse_tool_calls_outcome(kept_prefix, call_offset, &|i| match state
                .step_tool_ids
                .as_ref()
            {
                Some(ids) => ids.id_for(i),
                None => flm_agent::ToolCallId::new(format!(
                    "{}{i}",
                    flm_agent::parser::POSITIONAL_TOOL_CALL_ID_PREFIX
                )),
            });
        for (rel_idx, call) in prefix_outcome.calls.iter().enumerate() {
            surviving_ids.insert(call.id.clone());
            surviving_ids.insert(flm_agent::ToolCallId::new(format!(
                "{}{}",
                flm_agent::parser::POSITIONAL_TOOL_CALL_ID_PREFIX,
                call_offset.saturating_add(rel_idx)
            )));
        }
    }

    let mut removed_ids = std::collections::HashSet::new();
    if let Some(ref cursor_id) = state.tree.cursor
        && let Some(node) = state.tree.nodes.get_mut(cursor_id)
    {
        let result_ids: std::collections::HashSet<flm_agent::ToolCallId> = node
            .message
            .content
            .iter()
            .filter_map(|part| match part {
                flm_agent::ContentPart::ToolResult { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();
        for part in &node.message.content {
            if let flm_agent::ContentPart::ToolCall { id, name, .. } = part
                && !surviving_ids.contains(id)
                && !result_ids.contains(id)
            {
                if tool_name.is_none()
                    && name != flm_agent::types::RESERVED_UNKNOWN_TOOL_NAME
                    && flm_agent::types::is_valid_tool_name(name)
                {
                    tool_name = Some(name.clone());
                }
                removed_ids.insert(id.clone());
            }
        }
        if !removed_ids.is_empty() {
            node.message.content.retain(|part| {
                !matches!(
                    part,
                    flm_agent::ContentPart::ToolCall { id, .. } if removed_ids.contains(id)
                )
            });
            node.tool_timings.retain(|t| !removed_ids.contains(&t.id));
        }
    }
    if !removed_ids.is_empty() {
        state.metrics.recorded_events.retain(|rec| {
            !matches!(
                &rec.event,
                ChatEvent::ToolCall { id, .. } if removed_ids.contains(id)
            )
        });
    }

    let malformed =
        flm_agent::parser::MalformedToolCall::from_degenerate_repetition(tool_name, unclosed_slice);
    let unclosed_len = unclosed_slice.len();
    if state.metrics.all_steps_raw_text.ends_with(unclosed_slice) {
        let trimmed_len = state
            .metrics
            .all_steps_raw_text
            .len()
            .saturating_sub(unclosed_len);
        state.metrics.all_steps_raw_text.truncate(trimmed_len);
    } else {
        let mut cut = state
            .metrics
            .all_steps_raw_text
            .len()
            .saturating_sub(unclosed_len);
        while cut > 0 && !state.metrics.all_steps_raw_text.is_char_boundary(cut) {
            cut = cut.saturating_sub(1);
        }
        state.metrics.all_steps_raw_text.truncate(cut);
    }
    state.metrics.accumulated_full_text.truncate(open_pos);
    state.metrics.interrupted_tool_call_repetition = Some(malformed);
    true
}

/// Cut the degenerate repetition off this step's `text`, keeping it up to the last tool call
/// completed before the repetition; returns whether such a tool call survives.
///
/// The repeated tail spans at least `period_bytes * copies` bytes, so text before that point was
/// written before the model degenerated. A tool call the repetition interrupted (no closing tag
/// before the tail) is dropped with the tail and never executed.
fn drop_degenerate_tail(
    text: &mut String,
    repetition: flm_agent::agent_loop::TextRepetition,
) -> bool {
    let tail_bytes = repetition.period_bytes.saturating_mul(repetition.copies);
    let mut cut = text.len().saturating_sub(tail_bytes);
    while cut > 0 && !text.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    let Some(kept) = text.get(..cut) else {
        return false;
    };
    let think_end = last_closed_think_end(kept);
    let Some(after_think) = kept.get(think_end..) else {
        return false;
    };
    let closer_end = UNCLOSED_TOOL_CLOSERS
        .iter()
        .filter_map(|closer| {
            after_think
                .rfind(closer)
                .map(|rel| think_end.saturating_add(rel).saturating_add(closer.len()))
        })
        .fold(0usize, usize::max);
    let truncate_at = match last_completed_ministral_end(after_think) {
        Some(rel_end) => closer_end.max(think_end.saturating_add(rel_end)),
        None => closer_end,
    };
    if truncate_at == 0 {
        return false;
    }
    text.truncate(truncate_at);
    true
}

struct ToolCallMarkerPair {
    open: &'static str,
    close: &'static str,
}

const CALLING_TOOL_PHASE_TARGET: &str = "Calling tool...";
const GENERIC_BUFFERED_TOOL_NAME: &str = "tool";
const TAG_FUNCTION_CALL_OPEN_PREFIX: &str = "<function_call";
const TAG_FUNCTION_CALL_CLOSE: &str = "</function_call>";
const TAG_INVOKE_OPEN_PREFIX: &str = "<invoke";
const TAG_INVOKE_CLOSE: &str = "</invoke>";
const MINISTRAL_PARAGRAPH_CLOSE: &str = "\n\n";
const TOOL_CALL_OPEN_CLOSE_MARKERS: &[ToolCallMarkerPair] = &[
    ToolCallMarkerPair {
        open: flm_agent::parser::TAG_TOOL_CALL_START,
        close: flm_agent::parser::TAG_TOOL_CALL_END,
    },
    ToolCallMarkerPair {
        open: flm_agent::parser::TAG_GEMMA4_TOOL_CALL_START,
        close: flm_agent::parser::TAG_GEMMA4_TOOL_CALL_END,
    },
    ToolCallMarkerPair {
        open: TAG_FUNCTION_CALL_OPEN_PREFIX,
        close: TAG_FUNCTION_CALL_CLOSE,
    },
    ToolCallMarkerPair {
        open: TAG_INVOKE_OPEN_PREFIX,
        close: TAG_INVOKE_CLOSE,
    },
    ToolCallMarkerPair {
        open: flm_agent::parser::TAG_MINISTRAL_TOOL_CALLS,
        close: MINISTRAL_PARAGRAPH_CLOSE,
    },
    ToolCallMarkerPair {
        open: flm_agent::parser::HARMONY_RECIPIENT_PREFIX_TO,
        close: flm_agent::parser::HARMONY_CALL,
    },
    ToolCallMarkerPair {
        open: flm_agent::parser::HARMONY_RECIPIENT_PREFIX_ALT,
        close: flm_agent::parser::HARMONY_CALL,
    },
    ToolCallMarkerPair {
        open: flm_agent::parser::TAG_GCML_INVOKE_OPEN_PREFIX,
        close: flm_agent::parser::TAG_GCML_INVOKE_CLOSE,
    },
    ToolCallMarkerPair {
        open: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON,
        close: flm_tokenizer::chat_template::dialects::inkling2::INKLING2_END_MESSAGE,
    },
];

fn detect_unclosed_tool_call_marker(accumulated: &str) -> bool {
    TOOL_CALL_OPEN_CLOSE_MARKERS.iter().any(|pair| {
        accumulated.rfind(pair.open).is_some_and(|open_idx| {
            accumulated
                .get(open_idx.saturating_add(pair.open.len())..)
                .is_none_or(|tail| !tail.contains(pair.close))
        })
    })
}

fn check_content_repetition(
    detector: &mut flm_agent::agent_loop::TextRepetitionDetector,
    chunk: &str,
    parsed_events: &[flm_agent::StreamEvent],
    in_tool_call: bool,
) -> Option<flm_agent::agent_loop::TextRepetition> {
    let saw_tool_event = parsed_events
        .iter()
        .any(|ev| matches!(ev, flm_agent::StreamEvent::ToolCall(_)));
    if !saw_tool_event && !in_tool_call {
        return detector.push(chunk);
    }
    let periodic = detector.push_periodic_only(chunk);
    detector.reset_word_window();
    if periodic.is_some() {
        return periodic;
    }
    for ev in parsed_events {
        if let flm_agent::StreamEvent::Content(prose) = ev
            && let Some(word_rep) = detector.push_words_only(prose)
        {
            return Some(word_rep);
        }
    }
    None
}

async fn handle_token_event(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    (parser, buffering_tool_announced): (&mut StreamingToolParser, &mut Option<String>),
    (content_repetition, reasoning_repetition): (
        &mut flm_agent::agent_loop::TextRepetitionDetector,
        &mut flm_agent::agent_loop::TextRepetitionDetector,
    ),
    active_model_id: &str,
    sampled_token: Option<u32>,
    token_ev: TokenEvent,
) -> Option<bool> {
    match token_ev {
        TokenEvent::Content(chunk) => {
            record_token_metrics(ctx, state, active_model_id, sampled_token, &chunk).await;
            state.metrics.accumulated_full_text.push_str(&chunk);
            state.metrics.all_steps_raw_text.push_str(&chunk);
            let parsed_events = parser.push(&chunk);
            let mut started_tool_name: Option<String> = None;
            let mut finished_tool_event = false;
            for ev in &parsed_events {
                match ev {
                    flm_agent::StreamEvent::ToolCall(delta) => {
                        if delta.is_complete {
                            finished_tool_event = true;
                        } else if let Some(ref name) = delta.name
                            && !name.trim().is_empty()
                        {
                            started_tool_name = Some(name.clone());
                        }
                    }
                    flm_agent::StreamEvent::Content(_) => {
                        finished_tool_event = true;
                    }
                    flm_agent::StreamEvent::Reasoning(_) => {}
                }
            }
            if let Some(name) = started_tool_name {
                if buffering_tool_announced.as_deref() != Some(name.as_str()) {
                    *buffering_tool_announced = Some(name.clone());
                    emit_live_phase(
                        ctx,
                        active_model_id,
                        crate::nerd_stats::LiveInferencePhase::ExecutingTool {
                            tool_name: name,
                            target: CALLING_TOOL_PHASE_TARGET.to_owned(),
                        },
                    )
                    .await;
                }
            } else if parsed_events.is_empty()
                && !chunk.is_empty()
                && buffering_tool_announced.is_none()
                && (parser.is_in_tool_call()
                    || detect_unclosed_tool_call_marker(&state.metrics.accumulated_full_text))
            {
                *buffering_tool_announced = Some(GENERIC_BUFFERED_TOOL_NAME.to_owned());
                emit_live_phase(
                    ctx,
                    active_model_id,
                    crate::nerd_stats::LiveInferencePhase::ExecutingTool {
                        tool_name: GENERIC_BUFFERED_TOOL_NAME.to_owned(),
                        target: CALLING_TOOL_PHASE_TARGET.to_owned(),
                    },
                )
                .await;
            } else if finished_tool_event {
                *buffering_tool_announced = None;
            }
            let in_tool_call = buffering_tool_announced.is_some() || parser.is_in_tool_call();
            let rep =
                check_content_repetition(content_repetition, &chunk, &parsed_events, in_tool_call);
            process_stream_events(ctx, state, parsed_events).await;
            if let Some(rep) = rep {
                tracing::warn!(
                    period_bytes = rep.period_bytes,
                    copies = rep.copies,
                    "degenerate content repetition detected in token stream; stopping step"
                );
                if !try_recover_unclosed_tool_call_repetition(state)
                    && !drop_degenerate_tail(&mut state.metrics.accumulated_full_text, rep)
                {
                    state.metrics.step_limit_reached = true;
                }
                return Some(true);
            }
            None
        }
        TokenEvent::Reasoning(text) => {
            record_token_metrics(ctx, state, active_model_id, sampled_token, &text).await;
            let is_repetitive = reasoning_repetition.push(&text);
            let chat_ev = ChatEvent::Reasoning { text };
            if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                tracing::warn!("failed to apply reasoning event: {e}");
            }
            send_and_record(
                &chat_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
            if let Some(rep) = is_repetitive {
                tracing::warn!(
                    period_bytes = rep.period_bytes,
                    copies = rep.copies,
                    "degenerate reasoning repetition detected in token stream; stopping step"
                );
                state.metrics.step_limit_reached = true;
                return Some(true);
            }
            None
        }
        TokenEvent::Prefill {
            cached_tokens,
            processed_tokens,
            total_tokens,
        } => {
            report_prefill_progress(
                ctx,
                state,
                active_model_id,
                cached_tokens,
                processed_tokens,
                total_tokens,
            )
            .await;
            None
        }
        TokenEvent::Queued { queue_position, .. } => {
            super::emit_queue_position_status(ctx, state, queue_position).await;
            None
        }
        TokenEvent::Finish => {
            #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
            state
                .metrics
                .maybe_capture_backend_ttft_breakdown(ctx.conv_id.as_str(), active_model_id);
            Some(true)
        }
        TokenEvent::Error(err_msg) => {
            if let Some(r_id) = ctx.run_id {
                ctx.app
                    .run_registry
                    .update_status(
                        r_id,
                        RunStatus::Failed {
                            reason: err_msg.clone(),
                        },
                    )
                    .await;
            }
            let updated_ok = ctx.app.update_and_broadcast_live_state(
                ctx.conv_id,
                crate::overview::ConversationLiveState::Failed {
                    error_preview: err_msg.clone(),
                },
                None,
            );
            tracing::trace!(?updated_ok, "broadcast failed live state in token_stream");
            let err_ev = ChatEvent::Error(ChatError::BackendError { details: err_msg });
            if let Err(e) = state.tree.apply_event_to_active_message(&err_ev) {
                tracing::warn!("failed to apply token error event to active message: {e}");
            }
            send_and_record(
                &err_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
            Some(false)
        }
    }
}

/// Surface typed prompt-prefill progress: leave the queue, emit the prefix-cache restore once,
/// then prefill progress with the measured cache hit rate.
async fn report_prefill_progress(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    active_model_id: &str,
    cached_tokens: u32,
    processed_tokens: u32,
    total_tokens: u32,
) {
    if let Some(r_id) = ctx.run_id {
        ctx.app
            .run_registry
            .update_status(r_id, RunStatus::Running)
            .await;
    }
    let was_queued = matches!(
        state
            .metrics
            .recorded_events
            .iter()
            .rev()
            .find_map(|ev| match ev.event {
                ChatEvent::Queued { position } => Some(position > 0),
                _ => None,
            }),
        Some(true)
    );
    if was_queued {
        let unqueued_ev = ChatEvent::Queued { position: 0 };
        send_and_record(
            &unqueued_ev,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    }
    state.metrics.prompt_tokens = state.metrics.prompt_tokens.max(total_tokens);
    if cached_tokens > 0 && !state.metrics.prefix_restore_reported {
        state.metrics.prefix_restore_reported = true;
        emit_live_phase(
            ctx,
            active_model_id,
            crate::nerd_stats::LiveInferencePhase::RestoringPrefix {
                reused: cached_tokens,
            },
        )
        .await;
    }
    let done = u64::from(processed_tokens);
    let total = u64::from(total_tokens);
    let progress_ev = ChatEvent::OperationProgress {
        op: crate::events::OperationKind::Prefill,
        done,
        total,
        stage: if done >= total && total > 0 {
            crate::events::OperationStage::Completed
        } else {
            crate::events::OperationStage::Prefilling
        },
    };
    if let Err(err) = ctx.app.event_tx.send(progress_ev.clone()) {
        tracing::trace!("no active listeners for prefill progress: {err}");
    }
    if let Err(err) = ctx.stream_tx.send(progress_ev).await {
        tracing::trace!("stream closed on prefill progress: {err}");
    }
    emit_live_phase(
        ctx,
        active_model_id,
        crate::nerd_stats::LiveInferencePhase::PrefillingKvCache {
            processed_tokens,
            total_tokens,
            kv_cache_hit_rate: prefix_cache_hit_rate(cached_tokens, total_tokens),
        },
    )
    .await;
}

/// Share of the prompt the prefix cache restored, in `0.0..=1.0`.
fn prefix_cache_hit_rate(cached_tokens: u32, total_tokens: u32) -> f32 {
    if total_tokens == 0 {
        return 0.0;
    }
    let clamped = cached_tokens.min(total_tokens);
    let rate = f64::from(clamped) / f64::from(total_tokens);
    flm_config::sampling::FiniteF64::new(rate).map_or(0.0, flm_config::sampling::FiniteF64::as_f32)
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use flm_agent::agent_loop::TextRepetition;

    use super::{
        check_content_repetition, detect_unclosed_tool_call_marker, drop_degenerate_tail,
        extract_candidate_tool_name, find_unclosed_tool_call_opener,
    };

    #[test]
    fn closed_think_and_completed_ministral_are_not_treated_as_unclosed_tool_calls() {
        let rep_tail = "prose repeat ".repeat(30);
        let rep = TextRepetition {
            period_bytes: "prose repeat ".len(),
            copies: 24,
        };

        // 1. `<tool_call>` inside a closed `<think>...</think>` block + degenerate prose.
        let mut closed_think = format!("<think><tool_call>grep</tool_call></think> {rep_tail}");
        assert_eq!(find_unclosed_tool_call_opener(&closed_think), None);
        assert!(!drop_degenerate_tail(&mut closed_think, rep));

        // 2. Unclosed `<tool_call>` inside a closed `<|thought>...<thought|>` block + prose.
        let closed_gemma_think = format!("<|thought><tool_call>grep<thought|> {rep_tail}");
        assert_eq!(find_unclosed_tool_call_opener(&closed_gemma_think), None);

        // 3. Completed `[TOOL_CALLS][{"name":"grep","arguments":{}}]` + degenerate prose.
        let ministral_call = r#"[TOOL_CALLS][{"name":"grep","arguments":{}}]"#;
        let mut completed_ministral = format!("{ministral_call} {rep_tail}");
        assert_eq!(find_unclosed_tool_call_opener(&completed_ministral), None);
        assert!(drop_degenerate_tail(&mut completed_ministral, rep));
        assert_eq!(completed_ministral, ministral_call);

        // 4. Unclosed `[TOOL_CALLS][{"name":"grep",...` is still detected and extracts `"grep"`.
        let unclosed_ministral =
            format!(r#"[TOOL_CALLS][{{"name":"grep","arguments":{{"q":"{rep_tail}"#);
        let (pos, opener) = find_unclosed_tool_call_opener(&unclosed_ministral)
            .expect("unclosed [TOOL_CALLS] must be detected");
        assert_eq!(pos, 0);
        assert_eq!(
            extract_candidate_tool_name(opener, &unclosed_ministral),
            Some("grep".to_owned())
        );
    }

    #[test]
    fn completed_tool_call_with_svg_and_hourly_dicts_does_not_false_trigger() {
        let mut svg = String::from(r#"<svg viewBox="0 0 240 100"><path d="M 0 100"#);
        for hour in 1..24 {
            let y = 100 - (hour * 7) % 80;
            write!(svg, " L {} {y}", hour * 10).expect("write svg point");
        }
        svg.push_str(r#"" /></svg>"#);
        let mut rows = String::from("[");
        for hour in 0..24 {
            write!(rows, r#"{{"h":{hour},"s":0.0,"b":62,"g":0.4}},"#).expect("write row json");
        }
        rows.push(']');
        let chunk = format!(
            r#"<tool_call>{{"name":"file_write","arguments":{{"path":"v2_app/index.html","content":{}}}}}</tool_call>"#,
            serde_json::to_string(&format!("{svg}\n{rows}")).expect("serialize payload")
        );
        let mut parser = flm_agent::StreamingToolParser::new();
        let events = parser.push(&chunk);
        let mut detector = flm_agent::agent_loop::TextRepetitionDetector::new();
        assert_eq!(
            check_content_repetition(&mut detector, &chunk, &events, false),
            None
        );

        let salad = "wait maybe wait let wait maybe wait wait let maybe wait wait \
                     wait maybe let wait wait maybe wait let wait maybe wait wait \
                     let wait maybe wait wait wait maybe wait let wait wait maybe ";
        let mixed =
            format!(r#"<tool_call>{{"name":"list_dir","arguments":{{}}}}</tool_call> {salad}"#);
        let mut mixed_parser = flm_agent::StreamingToolParser::new();
        let mixed_events = mixed_parser.push(&mixed);
        let mut mixed_detector = flm_agent::agent_loop::TextRepetitionDetector::new();
        assert!(
            check_content_repetition(&mut mixed_detector, &mixed, &mixed_events, false).is_some(),
            "trailing word salad after completed tool call must still trigger"
        );
    }

    #[test]
    fn gemma4_close_tag_exits_tool_call_state_and_dialects_detect_unclosed_openers() {
        let mut parser =
            flm_agent::StreamingToolParser::new().with_dialect(flm_agent::ParserDialect::Gemma4);
        let open_chunk = "<|tool_call>call:read_file{path:<|\"|>src/lib.rs";
        let open_events = parser.push(open_chunk);
        assert!(
            parser.is_in_tool_call(),
            "Gemma-4 parser must report is_in_tool_call()=true while open; events={open_events:?}"
        );
        assert!(detect_unclosed_tool_call_marker(open_chunk));

        let close_chunk = "<|\"|>}<tool_call|> done";
        let close_events = parser.push(close_chunk);
        assert!(
            !parser.is_in_tool_call(),
            "Gemma-4 <tool_call|> close tag must exit tool-call state; events={close_events:?}"
        );
        let full = format!("{open_chunk}{close_chunk}");
        assert!(
            !detect_unclosed_tool_call_marker(&full),
            "detect_unclosed_tool_call_marker must recognize Gemma-4 <tool_call|> close tag"
        );

        let harmony = "<|channel|>commentary to=functions.read_file <|constrain|>json {\"path\":";
        let (h_pos, h_open) =
            find_unclosed_tool_call_opener(harmony).expect("Harmony unclosed opener");
        assert!(h_pos > 0);
        assert_eq!(
            extract_candidate_tool_name(h_open, &harmony[h_pos..]),
            Some("read_file".to_owned())
        );

        let gcml = "<｜GCML｜invoke name=\"list_dir\"><｜GCML｜parameter name=\"path\"";
        let (g_pos, g_open) = find_unclosed_tool_call_opener(gcml).expect("GCML unclosed opener");
        assert_eq!(g_pos, 0);
        assert_eq!(
            extract_candidate_tool_name(g_open, gcml),
            Some("list_dir".to_owned())
        );

        let inkling = "<|content_invoke_tool_json|>{\"name\":\"grep_search\",\"args\":{\"q\":";
        let (i_pos, i_open) =
            find_unclosed_tool_call_opener(inkling).expect("Inkling2 unclosed opener");
        assert_eq!(i_pos, 0);
        assert_eq!(
            extract_candidate_tool_name(i_open, inkling),
            Some("grep_search".to_owned())
        );
    }
}

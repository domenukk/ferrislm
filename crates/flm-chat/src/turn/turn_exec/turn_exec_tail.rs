//! Submodule `turn_exec_tail` extracted from `turn_exec.rs` (`L113.B`).

use flm_agent::types::RESERVED_UNKNOWN_TOOL_NAME;

pub(super) use super::*;

const DEFAULT_TOOL_APPROVAL_TIMEOUT_MS: u64 = crate::durable_control::DEFAULT_APPROVAL_TTL_MS;
const ESTIMATED_CHARS_PER_TOKEN: usize = 4;
const NON_TEXT_PART_TOKEN_ESTIMATE: u32 = 16;

pub(crate) async fn persist_in_flight_tree_snapshot(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    tree: &ConversationTree,
) {
    if app.is_conversation_ephemeral(conv_id) {
        app.save_ephemeral_tree(conv_id, tree.clone());
        let _merged = app.overview_index.upsert_from_store(tree.summary());
        return;
    }
    if let Err(err) = app
        .runtime_persistence
        .store
        .save_snapshot(conv_id, tree)
        .await
    {
        tracing::warn!(conv = %conv_id, error = %err, "failed to persist in-flight tool trajectory snapshot");
    } else {
        let merged = app.overview_index.upsert_from_store(tree.summary());
        tracing::trace!(
            conv = %merged.id,
            messages = merged.message_count,
            "persisted in-flight tool trajectory summary"
        );
    }
}

pub(super) async fn process_stream_events(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    events: Vec<flm_agent::StreamEvent>,
) {
    for ev in events {
        process_single_stream_event(ctx, state, ev).await;
    }
}

pub(super) async fn process_single_stream_event(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    ev: flm_agent::StreamEvent,
) {
    match ev {
        flm_agent::StreamEvent::Content(raw_text) => {
            let sanitized = flm_agent::stream::sanitize_stream_display_text(raw_text);
            let text = crate::crash_resume::strip_resumed_prefix(
                &mut state.resume_prefix_remaining,
                &sanitized,
            );
            if text.is_empty() {
                return;
            }
            let chat_ev = ChatEvent::Delta { text: text.clone() };
            if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                tracing::warn!("failed to apply delta event: {e}");
            }
            if let Some(ref mut buf) = state.commit_buffer
                && let Err(e) = crate::crash_resume::checkpoint_in_flight_delta(
                    ctx.app,
                    buf,
                    &state.tree,
                    &text,
                )
                .await
            {
                tracing::warn!("failed to checkpoint in-flight delta: {e}");
            }
            send_and_record(
                &chat_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
        }
        flm_agent::StreamEvent::Reasoning(raw_text) => {
            let text = flm_agent::stream::sanitize_stream_display_text(raw_text);
            if text.is_empty() {
                return;
            }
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
        }
        flm_agent::StreamEvent::ToolCall(delta) => {
            let tool_name = if let Some(name) = delta.name.as_deref() {
                name
            } else {
                tracing::debug!(
                    "ToolCall delta has no name; defaulting to '{RESERVED_UNKNOWN_TOOL_NAME}'"
                );
                RESERVED_UNKNOWN_TOOL_NAME
            };
            let valid_tool_name = match ToolName::try_new(tool_name) {
                Ok(name) => name,
                Err(err) => {
                    tracing::warn!("invalid tool name '{tool_name}': {err}");
                    ToolName::new(RESERVED_UNKNOWN_TOOL_NAME)
                }
            };
            // The parser numbers calls positionally (`call_N`); prefer any explicit provider ID
            // (`call_...` / `toolu_...`) cached per `call_index`, else use the scoped synthetic ID.
            let id = match state.step_tool_ids.as_mut() {
                Some(ids) => {
                    ids.resolve_streaming_id(delta.index, &state.metrics.accumulated_full_text)
                }
                None => delta.id,
            };
            let chat_ev = ChatEvent::ToolCall {
                id,
                name: valid_tool_name,
                args_delta: delta.arguments_delta,
            };
            if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                tracing::warn!("failed to apply tool call event: {e}");
            }
            send_and_record(
                &chat_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
        }
    }
}

/// Tool specs the conversation exposes to the model this step: the persisted conversation tool
/// set, else the tree's copy of it, else the registry's prompt tools.
pub(super) fn active_turn_tool_specs(
    ctx: &TurnContext<'_>,
    tree: &ConversationTree,
    tools: &flm_agent::ToolRegistry,
) -> Vec<flm_agent::ToolSpec> {
    ctx.app
        .runtime_persistence
        .conversation_tool_sets
        .read()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .get(ctx.conv_id)
        .map(crate::turn_prompt::ConversationToolSet::all_tools)
        .or_else(|| {
            tree.conversation_tool_set
                .as_ref()
                .map(crate::turn_prompt::ConversationToolSet::all_tools)
        })
        .filter(|specs| !specs.is_empty())
        .unwrap_or_else(|| tools.active_prompt_tool_specs())
}

fn reconcile_completed_tool_call_ids(
    state: &mut TurnRuntimeState,
    call_offset: usize,
    id_scope: &flm_agent::agent_loop::ids::RunIdScope,
    completed_tool_calls: &[flm_agent::ParsedToolCall],
) {
    for (rel_idx, call) in completed_tool_calls.iter().enumerate() {
        let abs_idx = call_offset.saturating_add(rel_idx);
        let positional_id = flm_agent::ToolCallId::new(format!(
            "{}{}",
            flm_agent::parser::POSITIONAL_TOOL_CALL_ID_PREFIX,
            abs_idx
        ));
        let scoped_id = id_scope.tool_call_id(call_offset, abs_idx);
        let resolved_name = match ToolName::try_new(&call.name) {
            Ok(name) => Some(name),
            Err(err) => {
                tracing::debug!(raw_name = %call.name, error = %err, "parsed tool call name failed ToolName validation");
                None
            }
        };
        if call.id != positional_id || call.id != scoped_id || resolved_name.is_some() {
            if let Some(ref cursor_id) = state.tree.cursor
                && let Some(node) = state.tree.nodes.get_mut(cursor_id)
            {
                for part in &mut node.message.content {
                    if let flm_agent::ContentPart::ToolCall { id, name, .. } = part
                        && (*id == positional_id || *id == scoped_id || *id == call.id)
                    {
                        *id = call.id.clone();
                        if let Some(ref valid_name) = resolved_name {
                            valid_name.as_str().clone_into(name);
                        }
                    }
                }
            }
            for rec in &mut state.metrics.recorded_events {
                if let ChatEvent::ToolCall { id, name, .. } = &mut rec.event
                    && (*id == positional_id || *id == scoped_id || *id == call.id)
                {
                    *id = call.id.clone();
                    if let Some(ref valid_name) = resolved_name {
                        *name = valid_name.clone();
                    }
                }
            }
        }
    }
}

pub(crate) async fn emit_queue_position_status(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    queue_position: u32,
) {
    if let Some(r_id) = ctx.run_id {
        let next_status = if queue_position == 0 {
            RunStatus::Running
        } else {
            RunStatus::Queued {
                position: queue_position,
            }
        };
        ctx.app.run_registry.update_status(r_id, next_status).await;
    }
    let next_live_state = if queue_position > 0 {
        crate::overview::ConversationLiveState::Queued {
            position: queue_position as usize,
        }
    } else {
        crate::overview::ConversationLiveState::Inferring {
            phase: crate::overview::STATUS_LABEL_RUNNING.to_owned(),
            tokens_generated: state.metrics.generated_tokens as usize,
        }
    };
    let updated_ok = ctx
        .app
        .update_and_broadcast_live_state(ctx.conv_id, next_live_state, None);
    tracing::trace!(?updated_ok, "updated live state in turn_exec_tail");
    let chat_ev = ChatEvent::Queued {
        position: queue_position,
    };
    send_and_record(
        &chat_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
}

pub(super) async fn process_tool_invocations(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    loop_detector: &mut flm_agent::LoopDetector,
    turn_taint: &mut TurnTaint,
    cancel_token: &flm_agent::CancellationToken,
    control_rx: Option<&mut mpsc::Receiver<TurnControl>>,
) -> bool {
    if state.metrics.cancelled || state.metrics.step_limit_reached {
        return false;
    }
    let call_offset = state.metrics.tool_invocations as usize;
    // Reuse the scope that keyed this step's live `ChatEvent::ToolCall` deltas, so the final IDs
    // (and every `ChatEvent::ToolResult`) match the cards the UI already shows.
    let id_scope = match state.step_tool_ids.take() {
        Some(ids) if ids.call_offset == call_offset => ids.scope,
        _ => flm_agent::agent_loop::ids::RunIdScope::generate(),
    };
    let tools = ctx.app.tools_for_conversation(ctx.conv_id);
    let active_specs = active_turn_tool_specs(ctx, &state.tree, &tools);
    let explicit_ids =
        flm_agent::types::extract_explicit_tool_call_ids(&state.metrics.accumulated_full_text);
    let resolve_call_id = |i: usize| {
        explicit_ids
            .get(i.saturating_sub(call_offset))
            .and_then(Option::clone)
            .unwrap_or_else(|| id_scope.tool_call_id(call_offset, i))
    };
    let mut parse_outcome = flm_agent::parser::parse_tool_calls_outcome(
        &state.metrics.accumulated_full_text,
        call_offset,
        &resolve_call_id,
    );
    parse_outcome.try_recover_unmatched_tool_calls_with_registry(
        &active_specs,
        &tools,
        call_offset,
        &resolve_call_id,
    );
    if active_specs.len() == 1
        && let Some(single_spec) = active_specs.first()
    {
        parse_outcome
            .try_parse_single_tool_json_fallback(single_spec, resolve_call_id(call_offset));
    }
    if let Some(interrupted) = state.metrics.interrupted_tool_call_repetition.take() {
        parse_outcome.malformed.push(interrupted);
    }
    let completed_tool_calls = parse_outcome.calls;
    reconcile_completed_tool_call_ids(state, call_offset, &id_scope, &completed_tool_calls);
    if parse_outcome.malformed.is_empty() && completed_tool_calls.is_empty() {
        state.metrics.malformed_streak = 0;
        return false;
    }

    let resolved_session = crate::turn_prompt::derive_turn_session(
        ctx.app,
        &state.tree.preset,
        &state.tree,
        ctx.run_id,
    )
    .await;
    let mut pending_malformed_observation: Option<String> = None;
    if parse_outcome.malformed.is_empty() {
        state.metrics.malformed_streak = 0;
    } else {
        state.metrics.malformed_streak = state.metrics.malformed_streak.saturating_add(1);
        for m in &parse_outcome.malformed {
            tracing::warn!(
                streak = state.metrics.malformed_streak,
                reason = m.reason.as_str(),
                name = ?m.name,
                excerpt = %m.raw_excerpt,
                "model emitted a malformed tool call in flm-chat turn"
            );
        }
        if let Some(retries_left) = flm_agent::agent_loop::MAX_MALFORMED_TOOL_CALL_RETRIES
            .checked_sub(state.metrics.malformed_streak)
        {
            let valid_tools: Vec<String> = if active_specs.is_empty() {
                tools
                    .tool_specs()
                    .into_iter()
                    .map(|s| s.name.as_str().to_owned())
                    .collect()
            } else {
                active_specs
                    .iter()
                    .map(|s| s.name.as_str().to_owned())
                    .collect()
            };
            let model_hint = {
                let backend_id = resolved_session.turn_backend.model_id();
                if backend_id.trim().is_empty() {
                    resolved_session.preset.model.as_deref().unwrap_or("")
                } else {
                    backend_id
                }
            };
            let dialect = flm_agent::agent_loop::MalformedToolCallDialect::resolve(
                model_hint,
                resolved_session.turn_backend.caps().execution_path,
                &parse_outcome.malformed,
            );
            match flm_agent::agent_loop::render_malformed_tool_call_observation(
                &parse_outcome.malformed,
                &valid_tools,
                retries_left,
                dialect,
            ) {
                Ok(observation) => {
                    if completed_tool_calls.is_empty() {
                        if let Err(err) = state.tree.append_user_message(observation, Vec::new()) {
                            tracing::warn!(
                                "failed to append malformed tool call observation: {err}"
                            );
                        } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
                            tracing::warn!(
                                "failed to append assistant placeholder after malformed tool call: {err}"
                            );
                        }
                        persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
                        return true;
                    }
                    pending_malformed_observation = Some(observation);
                }
                Err(err) => {
                    tracing::warn!("failed to render malformed tool call observation: {err}");
                }
            }
        } else {
            state.metrics.step_limit_reached = true;
            return false;
        }
    }
    if completed_tool_calls.is_empty() {
        return false;
    }

    let expected_idle = flm_agent::estimate_expected_idle(&tools, &completed_tool_calls);
    if let Some(ref session_id) = resolved_session.request_session_id
        && let Some(yield_handler) = resolved_session
            .turn_backend
            .create_yield_handler(session_id)
    {
        yield_handler.on_yield(flm_agent::Yielded { expected_idle });
    }
    if let Some(r_id) = ctx.run_id {
        let expected_idle_ms = expected_idle.map(|d| match u64::try_from(d.as_millis()) {
            Ok(ms) => ms,
            Err(overflow) => {
                tracing::debug!(
                    error = %overflow,
                    fallback_ms = DEFAULT_TOOL_APPROVAL_TIMEOUT_MS,
                    "expected_idle duration overflowed u64; clamping to default approval timeout"
                );
                DEFAULT_TOOL_APPROVAL_TIMEOUT_MS
            }
        });
        ctx.app
            .run_registry
            .update_status(r_id, RunStatus::Yielded { expected_idle_ms })
            .await;
    }

    if let Some(first_call) = completed_tool_calls.first() {
        let model_id = resolve_turn_model_id(ctx, state).await;
        emit_live_phase(
            ctx,
            &model_id,
            crate::nerd_stats::LiveInferencePhase::ExecutingTool {
                tool_name: first_call.name.clone(),
                target: format!("1/{}", completed_tool_calls.len()),
            },
        )
        .await;
    }

    let executed_waves = crate::turn_tool_dispatch::execute_step_tool_waves(
        ctx,
        state,
        completed_tool_calls,
        loop_detector,
        turn_taint,
        cancel_token,
        control_rx,
    )
    .await;
    if let Some(observation) = pending_malformed_observation
        && !state.metrics.cancelled
        && !state.metrics.step_limit_reached
    {
        if let Err(err) = state.tree.append_user_message(observation, Vec::new()) {
            tracing::warn!("failed to append mixed-step malformed tool call observation: {err}");
        } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
            tracing::warn!(
                "failed to append assistant placeholder after mixed-step malformed tool call: {err}"
            );
        }
        persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
        return true;
    }
    executed_waves
}

pub(super) async fn run_post_cancel_ack_step(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    run_id: Option<&RunId>,
) {
    let max_post_cancel_steps = ctx.app.config_service.snapshot().map_or(
        ctx.app.config.agent_config.agent.max_post_cancel_steps,
        |s| s.config.agent.max_post_cancel_steps,
    );
    if max_post_cancel_steps == 0 {
        return;
    }

    let mut req = prepare_turn_request(ctx.app, &state.tree.preset, &state.tree, run_id).await;
    req.tool_choice = None;
    req.tools.clear();

    let active_model_id = resolve_turn_model_id(ctx, state).await;
    let turn_backend = ctx.app.backend_for_model(&active_model_id);
    let mut handle = match turn_backend.generate(req).await {
        Ok(h) => h,
        Err(err) => {
            tracing::warn!("post-cancel acknowledgement generation failed: {err}");
            return;
        }
    };

    let mut streamed_any = false;
    loop {
        let timed_event =
            tokio::time::timeout(std::time::Duration::from_secs(5), handle.next_event()).await;
        match timed_event {
            Ok(Some(TokenEvent::Content(chunk))) => {
                streamed_any = true;
                let chat_ev = ChatEvent::Delta {
                    text: chunk.clone(),
                };
                if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                    tracing::warn!("failed to apply delta event during post-cancel ack: {e}");
                }
                send_and_record(
                    &chat_ev,
                    ctx.conv_id,
                    ctx.turn_id,
                    ctx.stream_tx,
                    &mut state.metrics.recorded_events,
                )
                .await;
                state.metrics.generated_tokens = state.metrics.generated_tokens.saturating_add(1);
            }
            Ok(Some(TokenEvent::Finish) | None) => break,
            Ok(Some(TokenEvent::Reasoning(r))) => {
                send_and_record(
                    &ChatEvent::Reasoning { text: r },
                    ctx.conv_id,
                    ctx.turn_id,
                    ctx.stream_tx,
                    &mut state.metrics.recorded_events,
                )
                .await;
            }
            Ok(Some(TokenEvent::Queued { .. } | TokenEvent::Prefill { .. })) => {}
            Ok(Some(TokenEvent::Error(err))) => {
                tracing::warn!("post-cancel acknowledgement received error: {err}");
                break;
            }
            Err(err) => {
                tracing::debug!(error = %err, "post-cancel ack timed out");
                break;
            }
        }
    }

    if !streamed_any {
        let fallback = flm_agent::DEFAULT_POST_CANCEL_ACK_TEXT.to_owned();
        let chat_ev = ChatEvent::Delta { text: fallback };
        if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
            tracing::warn!("failed to apply fallback delta event: {e}");
        }
        send_and_record(
            &chat_ev,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
        state.metrics.generated_tokens = state.metrics.generated_tokens.saturating_add(1);
    }
}

const STEP_LIMIT_WRAPUP_CHUNK_TIMEOUT_SECS: u64 = 20;

pub(super) async fn run_step_limit_wrapup_step(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    max_steps: usize,
    run_id: Option<&RunId>,
) {
    let mut req = prepare_turn_request(ctx.app, &state.tree.preset, &state.tree, run_id).await;
    req.tool_choice = None;
    req.tools.clear();
    req.messages.push(flm_agent::Message::user(format!(
        "Tool step limit ({max_steps} steps) reached for this turn. Without calling any tools, concisely summarize what was completed and verified, and note anything remaining so the user can reply to continue."
    )));

    let active_model_id = resolve_turn_model_id(ctx, state).await;
    let turn_backend = ctx.app.backend_for_model(&active_model_id);
    let mut streamed_any = false;

    match turn_backend.generate(req).await {
        Ok(mut handle) => loop {
            let timed_event = tokio::time::timeout(
                std::time::Duration::from_secs(STEP_LIMIT_WRAPUP_CHUNK_TIMEOUT_SECS),
                handle.next_event(),
            )
            .await;
            match timed_event {
                Ok(Some(TokenEvent::Content(chunk))) => {
                    if !chunk.is_empty() {
                        streamed_any = true;
                        let chat_ev = ChatEvent::Delta { text: chunk };
                        if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                            tracing::warn!("failed applying step-limit wrapup delta: {e}");
                        }
                        send_and_record(
                            &chat_ev,
                            ctx.conv_id,
                            ctx.turn_id,
                            ctx.stream_tx,
                            &mut state.metrics.recorded_events,
                        )
                        .await;
                        state.metrics.generated_tokens =
                            state.metrics.generated_tokens.saturating_add(1);
                    }
                }
                Ok(Some(TokenEvent::Finish) | None) => break,
                Ok(Some(TokenEvent::Reasoning(r))) => {
                    send_and_record(
                        &ChatEvent::Reasoning { text: r },
                        ctx.conv_id,
                        ctx.turn_id,
                        ctx.stream_tx,
                        &mut state.metrics.recorded_events,
                    )
                    .await;
                }
                Ok(Some(TokenEvent::Queued { .. } | TokenEvent::Prefill { .. })) => {}
                Ok(Some(TokenEvent::Error(err))) => {
                    tracing::warn!("step-limit wrapup received backend error: {err}");
                    break;
                }
                Err(err) => {
                    tracing::debug!(error = %err, "step-limit wrapup chunk timed out");
                    break;
                }
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "step-limit wrapup generation skipped; using fallback notice");
        }
    }

    let notice = if streamed_any {
        format!("\n\n*(Paused after {max_steps} tool steps — reply to continue.)*")
    } else {
        format!(
            "Paused after reaching the {max_steps}-step tool limit for this turn. Reply \"continue\" to keep going."
        )
    };
    let notice_ev = ChatEvent::Delta { text: notice };
    if let Err(e) = state.tree.apply_event_to_active_message(&notice_ev) {
        tracing::warn!("failed applying step-limit notice delta: {e}");
    }
    send_and_record(
        &notice_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
    state.metrics.generated_tokens = state.metrics.generated_tokens.saturating_add(1);
}

/// Attempts to resume an in-flight interrupted turn from its two-slot rolling `.flmprefix.slot{0,1}` ring (`L103.I.1`).
///
/// Returns the committed token count restored from the latest valid slot, or `None` if no valid slot exists.
///
/// # Errors
/// Returns [`ChatError`] if ring inspection fails.
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub fn resume_in_flight_turn_from_rolling_ring(
    store_dir: impl AsRef<std::path::Path>,
    turn_id: &str,
    compat_key: &flm_runtime::prefix_cache::PrefixCompatibilityKey,
    session_state: Option<&mut flm_runtime::SessionState>,
) -> Result<Option<usize>, ChatError> {
    let ring =
        flm_runtime::prefix_cache::RollingPrefixRing::new(store_dir, turn_id, compat_key.clone());
    let mut radix = flm_runtime::prefix_cache::radix::RadixKvCache::new();
    if let Some(state) = session_state {
        radix
            .restore_from_rolling_ring(&ring, state)
            .map_err(|err| ChatError::Internal {
                details: format!("Prefix ring open failed: {err}"),
            })
    } else {
        match ring.open_latest_valid() {
            Ok(Some(c)) => Ok(Some(c.committed_seq_len)),
            Ok(None) => Ok(None),
            Err(err) => Err(ChatError::Internal {
                details: format!("Prefix ring open failed: {err}"),
            }),
        }
    }
}

/// Input parameters for [`resume_in_flight_prefill_recovery`].
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub struct InFlightPrefillRecoveryArgs<'a> {
    /// Directory containing the rolling prefix ring (`prefix_ring.dat`).
    pub store_dir: &'a std::path::Path,
    /// Active turn identifier being recovered.
    pub turn_id: &'a str,
    /// Model and quantization compatibility key for the prefix cache.
    pub compat_key: &'a flm_runtime::prefix_cache::PrefixCompatibilityKey,
    /// Loaded model weights and layers.
    pub model: &'a flm_engine::Model,
    /// Complete prompt token sequence for the turn.
    pub tokens: &'a [u32],
    /// Session KV/KDA state to restore into and continue prefilling.
    pub session_state: &'a mut flm_runtime::SessionState,
    /// Output logits buffer for the final prefill step.
    pub out_logits: &'a mut [f32],
    /// Chunked prefill driver to resume evaluation from the committed checkpoint.
    pub driver: flm_engine::prefill::ChunkedPrefill,
}

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
impl std::fmt::Debug for InFlightPrefillRecoveryArgs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightPrefillRecoveryArgs")
            .field("store_dir", &self.store_dir)
            .field("turn_id", &self.turn_id)
            .finish_non_exhaustive()
    }
}

/// Recovers an in-flight turn from its rolling prefix ring, restoring KV/KDA states and evaluating suffix tokens (`L103.I.1`).
///
/// # Errors
/// Returns [`ChatError`] if ring inspection or prefill resumption fails.
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub fn resume_in_flight_prefill_recovery(
    args: InFlightPrefillRecoveryArgs<'_>,
) -> Result<Option<usize>, ChatError> {
    let InFlightPrefillRecoveryArgs {
        store_dir,
        turn_id,
        compat_key,
        model,
        tokens,
        session_state,
        out_logits,
        driver,
    } = args;
    let Some(committed) = resume_in_flight_turn_from_rolling_ring(
        store_dir,
        turn_id,
        compat_key,
        Some(session_state),
    )?
    else {
        return Ok(None);
    };
    let evaluated = driver
        .resume_from_prefill_checkpoint(model, tokens, session_state, out_logits, committed)
        .map_err(|err| ChatError::Internal {
            details: format!("Prefill resume from rolling ring failed: {err}"),
        })?;
    Ok(Some(evaluated))
}

// Tool approval and execution dispatch helpers extracted to crate::turn_tool_dispatch.
// Turn finalization and event recording helpers extracted to crate::turn_finish.

pub(crate) async fn resolve_turn_model_id(
    ctx: &TurnContext<'_>,
    state: &TurnRuntimeState,
) -> String {
    if let Some(run_id) = ctx.run_id
        && let Some(snap) = ctx.app.run_registry.get_snapshot(run_id).await
    {
        let run_model = snap.spec.model.model.trim();
        if !run_model.is_empty() {
            return run_model.to_owned();
        }
    }
    let preset_model = {
        let presets = ctx.app.presets.read().await;
        presets
            .get(&state.tree.preset)
            .and_then(|p| p.model.clone())
    };
    if let Some(m) = preset_model.filter(|s| !s.trim().is_empty()) {
        return m;
    }
    let active = ctx.app.active_model_id();
    if !active.trim().is_empty() {
        return active;
    }
    if ctx.app.backend.caps().execution_path == flm_agent::ExecutionPath::Remote {
        return crate::names::MODEL_ID_REMOTE_DEFAULT.to_owned();
    }
    crate::names::MODEL_ID_LOCAL_DEFAULT.to_owned()
}

pub(super) async fn emit_live_phase(
    ctx: &TurnContext<'_>,
    model_id: &str,
    phase: crate::nerd_stats::LiveInferencePhase,
) {
    let active_subagents = ctx
        .app
        .active_subagents_for_conversation(ctx.conv_id, ctx.run_id)
        .await;
    let live_state =
        crate::overview::ConversationLiveState::from_live_inference_phase(&phase, active_subagents);
    if let Some(updated) = ctx
        .app
        .update_and_broadcast_live_state(ctx.conv_id, live_state, None)
        && let Err(err) = ctx
            .stream_tx
            .send(ChatEvent::ConversationSummaryUpdated {
                summary: Box::new(updated),
            })
            .await
    {
        tracing::trace!("stream_tx closed on ConversationSummaryUpdated: {err}");
    }
    let snap = crate::nerd_stats::LivePhaseSnapshot::from_phase(model_id, phase);
    let ev = ChatEvent::LivePhaseChanged(snap);
    if let Err(err) = ctx.app.event_tx.send(ev.clone()) {
        tracing::trace!("no active listeners for LivePhaseChanged: {err}");
    }
    if let Err(err) = ctx.stream_tx.send(ev).await {
        tracing::trace!("stream_tx closed on LivePhaseChanged: {err}");
    }
}

pub(super) async fn emit_step_start_live_phase(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    req: &flm_agent::GenerateRequest,
) -> String {
    let model_id = resolve_turn_model_id(ctx, state).await;
    let family = flm_config::ModelRuntimeFamily::from_model_id(&model_id);
    let est_tokens: u32 = req
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .map(|p| match p {
            flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                match u32::try_from(t.len().div_euclid(ESTIMATED_CHARS_PER_TOKEN)) {
                    Ok(v) => v.max(1),
                    Err(overflow) => {
                        tracing::debug!(
                            error = %overflow,
                            "estimated token count overflowed u32; saturating"
                        );
                        u32::MAX
                    }
                }
            }
            _ => NON_TEXT_PART_TOKEN_ESTIMATE,
        })
        .sum();
    state.metrics.prompt_tokens = state.metrics.prompt_tokens.max(est_tokens.max(1));
    let initial_phase = match family {
        flm_config::ModelRuntimeFamily::OsSystem => {
            let provider = flm_config::OsSystemProviderPreset::from_id_or_slug(&model_id)
                .map_or("OS System NPU", |p| p.provider_label());
            let sys_id = model_id
                .split_once(':')
                .map_or(model_id.as_str(), |(_, rest)| rest);
            crate::nerd_stats::LiveInferencePhase::OsNpuInferring {
                model_id: model_id.clone(),
                provider_label: provider.to_owned(),
                system_model_id: sys_id.to_owned(),
            }
        }
        flm_config::ModelRuntimeFamily::CloudApi => {
            crate::nerd_stats::LiveInferencePhase::ConnectingToServer {
                endpoint: "remote".to_owned(),
                model_id: model_id.clone(),
            }
        }
        flm_config::ModelRuntimeFamily::LocalWeights => {
            if ctx.app.backend.caps().execution_path == flm_agent::ExecutionPath::Remote {
                crate::nerd_stats::LiveInferencePhase::ConnectingToServer {
                    endpoint: "remote".to_owned(),
                    model_id: model_id.clone(),
                }
            } else {
                crate::nerd_stats::LiveInferencePhase::TokenizingPrompt {
                    token_count: est_tokens.max(1),
                }
            }
        }
    };
    emit_live_phase(ctx, &model_id, initial_phase).await;
    model_id
}

pub(super) async fn forward_remote_transport_status(
    ctx: &TurnContext<'_>,
    fallback_model_id: &str,
    ev: crate::remote_transport::live_stream::RemoteTransportStatusEvent,
) {
    if !ev.model_id.trim().is_empty() && !ev.model_id.eq_ignore_ascii_case(fallback_model_id) {
        return;
    }
    let model_id = if ev.model_id.trim().is_empty() {
        fallback_model_id.to_owned()
    } else {
        ev.model_id
    };
    let endpoint = if ev.endpoint_url.trim().is_empty() {
        "remote".to_owned()
    } else {
        ev.endpoint_url
    };
    if let Some(tool_name) = ev.buffering_tool_name {
        emit_live_phase(
            ctx,
            &model_id,
            crate::nerd_stats::LiveInferencePhase::ExecutingTool {
                tool_name,
                target: "Calling tool...".to_owned(),
            },
        )
        .await;
        return;
    }
    if let Some(phase) = crate::nerd_stats::LiveInferencePhase::from_remote_connection_state(
        &ev.state,
        &endpoint,
        &model_id,
        ev.reason.as_deref(),
    ) {
        emit_live_phase(ctx, &model_id, phase).await;
    }
}

pub(crate) async fn poll_turn_control_rx(
    rx: &mut Option<&mut mpsc::Receiver<TurnControl>>,
) -> TurnControl {
    let maybe_msg = match rx.as_deref_mut() {
        Some(ch) => ch.recv().await,
        None => None,
    };
    if let Some(msg) = maybe_msg {
        return msg;
    }
    *rx = None;
    std::future::pending().await
}

pub(crate) async fn handle_in_flight_control_message(
    ctx: &TurnContext<'_>,
    cancel_token: &flm_agent::CancellationToken,
    ctrl: TurnControl,
) -> bool {
    use crate::turn_control::SteerMode;
    match ctrl {
        TurnControl::Cancel { .. }
        | TurnControl::Steer {
            mode: SteerMode::Interrupt,
            ..
        } => {
            cancel_token.cancel();
            false
        }
        TurnControl::Steer {
            mode: SteerMode::NextTurn | SteerMode::AfterCurrentTool | SteerMode::Note,
            text,
        } => {
            let item = crate::queue::QueuedMessageItem::next_turn(text.to_string(), Vec::new());
            let app = crate::app::ChatApp {
                inner: Arc::clone(ctx.app),
            };
            if let Err(e) = app.queue_message(ctx.conv_id.clone(), item).await {
                tracing::warn!("failed to queue next turn steer during backend generate: {e}");
            }
            true
        }
        TurnControl::Approval { id, decision } => {
            if let Err(err) = crate::turn_control::respond_to_approval(ctx.app, id, decision).await
            {
                tracing::debug!(
                    error = %err,
                    turn_id = %ctx.turn_id,
                    "in-flight TurnControl::Approval had no matching pending approval"
                );
            }
            true
        }
        TurnControl::Answer { id, answer } => {
            if let Err(err) = ctx
                .app
                .execution_context
                .question_broker
                .submit_answer(answer)
            {
                tracing::debug!(
                    error = %err,
                    question_id = %id,
                    turn_id = %ctx.turn_id,
                    "in-flight TurnControl::Answer had no waiting question receiver"
                );
            }
            true
        }
        TurnControl::SendInput { target, bytes } => {
            let input_text = String::from_utf8_lossy(&bytes);
            let delivered_pipe = ctx
                .app
                .execution_context
                .runtime
                .deliver_stdin_to_child(&target, &input_text);
            let recorded_task = ctx
                .app
                .execution_context
                .runtime
                .send_input(&target, input_text.as_ref());
            tracing::debug!(
                turn_id = %ctx.turn_id,
                target = %target,
                delivered_pipe,
                recorded_task,
                "routed in-flight TurnControl::SendInput"
            );
            true
        }
        TurnControl::Pause => {
            let newly_paused = ctx
                .app
                .pre_paused_turns
                .lock()
                .await
                .insert(ctx.turn_id.clone());
            tracing::debug!(
                newly_paused,
                turn_id = %ctx.turn_id,
                "turn marked pre-paused during backend generation"
            );
            true
        }
        TurnControl::Step { mutated_args } => {
            let cleared_pre_pause = ctx.app.pre_paused_turns.lock().await.remove(ctx.turn_id);
            tracing::debug!(
                cleared_pre_pause,
                has_mutated_args = mutated_args.is_some(),
                turn_id = %ctx.turn_id,
                "cleared pre-pause flag on in-flight TurnControl::Step"
            );
            true
        }
        TurnControl::RejectPausedTool { reason } => {
            let cleared_pre_pause = ctx.app.pre_paused_turns.lock().await.remove(ctx.turn_id);
            tracing::debug!(
                cleared_pre_pause,
                ?reason,
                turn_id = %ctx.turn_id,
                "cleared pre-pause flag on in-flight TurnControl::RejectPausedTool"
            );
            true
        }
    }
}

pub(super) async fn await_backend_generate_with_live_status(
    ctx: &TurnContext<'_>,
    active_model_id: &str,
    step_handoff_key: &str,
    req: flm_agent::GenerateRequest,
    cancel_token: &flm_agent::CancellationToken,
    mut control_rx: Option<&mut mpsc::Receiver<TurnControl>>,
    remote_status_rx: &mut tokio::sync::broadcast::Receiver<
        crate::remote_transport::live_stream::RemoteTransportStatusEvent,
    >,
) -> Option<Result<Box<dyn flm_agent::GenerationHandle>, String>> {
    let turn_backend = ctx.app.backend_for_model(active_model_id);
    let mut gen_fut = std::pin::pin!(flm_agent::types::with_step_handoff_key(
        step_handoff_key,
        turn_backend.generate(req),
    ));
    loop {
        tokio::select! {
            biased;
            () = cancel_token.cancelled() => {
                return None;
            }
            ctrl = poll_turn_control_rx(&mut control_rx) => {
                if !handle_in_flight_control_message(ctx, cancel_token, ctrl).await {
                    return None;
                }
            }
            Ok(status_ev) = remote_status_rx.recv() => {
                forward_remote_transport_status(ctx, active_model_id, status_ev).await;
            }
            res = &mut gen_fut => {
                while let Ok(status_ev) = remote_status_rx.try_recv() {
                    forward_remote_transport_status(ctx, active_model_id, status_ev).await;
                }
                return Some(res);
            }
        }
    }
}

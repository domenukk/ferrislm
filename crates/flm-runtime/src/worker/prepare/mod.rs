//! Session preparation, token resolution, and anchor snapshotting.
#![forbid(unsafe_code)]
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{Role, TokenCount, TurnId};
use flm_engine::{Engine, SessionState};
use flm_tokenizer::chat_template::{ChatTemplate, ThinkingOption};
use tokio::sync::mpsc;

pub(super) use super::breakdown::{
    FinalizePreparedSessionArgs, PrepareAbortSpec, PreparedPrefillTelemetry,
    abort_prepare_and_finish_in_flight, capture_pregen_anchor_and_ckpt, finalize_prepared_session,
    resolve_effective_boundary_indices, resolve_max_anchors, saturate_u32,
};
pub use super::{
    chat_conv::{
        compute_boundaries_from_rendered, compute_message_boundary_indices_single_pass,
        extract_media_slots_from_messages, prefill_attached_media_slots_if_any,
        resolve_divergence_role,
    },
    staged_tools::{
        RenderedPromptDiagnostic, ScopedRequestTools, build_scoped_request_tools,
        compute_request_config_fingerprint, format_messages_to_prompt,
        format_messages_to_prompt_with_tools, last_rendered_prompt_diagnostic,
        stage_request_tools_and_compute_fingerprint, stage_request_tools_with_key,
    },
};
use super::{
    chat_conv::{convert_agent_messages_to_chat_with_format, trim_trailing_empty_assistant},
    decode::{LoraSlicePrefill, emit_failed_error, prefill_prompt_slice_with_lora},
    types::{AnchorPrefillParams, CachedBaseChatTemplate, PreparedSessionOutcome, WorkerContext},
};
pub(crate) use super::{
    staged_tools::resolve_prompt_tokens,
    types::{ResolvedInitialState, ResolvedSessionWithMetrics},
};

/// Single-pass rendered and tokenized prompt for request execution (`Track L153.A.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// Full rendered prompt text.
    pub text: String,
    /// Token IDs corresponding to the full rendered prompt.
    pub tokens: Vec<u32>,
    /// Byte/token message boundary indices.
    pub message_boundaries: Vec<usize>,
    /// Lowered inline multimodal [`flm_tokenizer::PromptPlan`] when the request references media
    /// attachments (`Track L209.A`).
    pub multimodal_plan: Option<flm_tokenizer::PromptPlan>,
}

pub use flm_tokenizer::chat_template::{
    PROMPT_RENDER_COUNT, preload_template_sources_at_mount, prompt_render_count_total,
    record_prompt_render, reset_prompt_render_count_total,
};

/// Tokenize counter for prompt templates (`Track L153.A.5`).
pub static PROMPT_TOKENIZE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Render chat template and record prompt template render (`L153.A.5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if template rendering fails.
pub fn render_chat_template(
    template: &ChatTemplate,
    messages: &[flm_tokenizer::ChatMessage],
    add_generation_prompt: bool,
) -> flm_common::Result<String> {
    record_prompt_render();
    template.render(messages, add_generation_prompt)
}

/// Tokenize a rendered prompt string and increment [`PROMPT_TOKENIZE_COUNT`] (`L153.A.5`).
///
/// # Errors
/// Returns an error string if tokenizer encoding fails.
pub fn tokenize_rendered_prompt(
    tokenizer: &dyn flm_tokenizer::Tokenizer,
    rendered_text: &str,
) -> Result<Vec<u32>, String> {
    let tokens = tokenizer
        .encode(rendered_text, true)
        .map_err(|e| format!("Tokenizer encode error: {e}"))?;
    PROMPT_TOKENIZE_COUNT.fetch_add(1, Ordering::SeqCst);
    Ok(tokens)
}

pub(super) fn should_add_generation_prompt(
    max_tokens: Option<usize>,
    has_trailing_assistant_prefix: bool,
    prefix_messages: &[flm_tokenizer::ChatMessage],
) -> bool {
    !(max_tokens == Some(0)
        && !has_trailing_assistant_prefix
        && prefix_messages
            .last()
            .is_some_and(|m| m.role == flm_tokenizer::ChatRole::System))
}

/// Resolve the uncustomized base [`ChatTemplate`] for `engine` once per engine instance.
///
/// # Errors
/// Returns an error string if template resolution fails.
pub(crate) fn resolve_base_chat_template(engine: &Engine) -> Result<ChatTemplate, String> {
    let model_type = engine
        .model
        .config
        .model_type
        .as_deref()
        .unwrap_or_else(|| engine.model.spec().arch.as_str());
    let template_source = match engine.model.model_dir {
        Some(ref dir) => {
            flm_tokenizer::CheckpointTemplateSource::from_model_dir(dir).with_model_type(model_type)
        }
        None => flm_tokenizer::CheckpointTemplateSource::from_model_type(model_type),
    };
    ChatTemplate::resolve(&template_source)
        .map_err(|e| format!("Chat template resolution error: {e}"))
}

/// Resolve the effective [`ThinkingOption`] against `base_tpl` (matching `LocalBackend::new`).
pub(super) const fn resolve_request_thinking_option(
    base_tpl: &ChatTemplate,
    enable_thinking: Option<bool>,
) -> ThinkingOption {
    if !base_tpl.supports_thinking {
        return ThinkingOption::Off;
    }
    match enable_thinking {
        Some(true) => ThinkingOption::On,
        Some(false) => ThinkingOption::Off,
        None => base_tpl.thinking,
    }
}

/// Produce a [`RenderedPrompt`] exactly once per request (`L153.A.5`).
///
/// # Errors
/// Returns an error string if prompt template rendering fails.
pub fn render_prompt_once(
    engine: &Engine,
    req: &GenerateRequest,
) -> Result<RenderedPrompt, String> {
    render_prompt_once_with_cache(engine, None, req)
}

/// Produce a [`RenderedPrompt`] using an optional worker-cached base [`ChatTemplate`].
///
/// # Errors
/// Returns an error string if prompt template rendering fails.
pub(crate) fn render_prompt_once_with_cache(
    engine: &Engine,
    cached_base_template: Option<&CachedBaseChatTemplate>,
    req: &GenerateRequest,
) -> Result<RenderedPrompt, String> {
    if let Some(tokens) = &req.prompt_tokens {
        PROMPT_TOKENIZE_COUNT.fetch_add(1, Ordering::SeqCst);
        let boundaries = (0..tokens.len()).collect();
        let prompt_text = match &req.prompt {
            Some(p) => p.clone(),
            None => String::new(),
        };
        return Ok(RenderedPrompt {
            text: prompt_text,
            tokens: tokens.clone(),
            message_boundaries: boundaries,
            multimodal_plan: None,
        });
    }

    if let Some(prompt) = &req.prompt {
        let mut attachments = Vec::new();
        let sentinel_prompt = flm_tokenizer::multimodal_plan::replace_inline_media_markers_in_text(
            prompt,
            &mut attachments,
        );
        if !attachments.is_empty() {
            let plan = super::chat_conv::lower_sentinel_rendered_prompt_for_engine(
                engine,
                &sentinel_prompt,
                &attachments,
            )?;
            PROMPT_TOKENIZE_COUNT.fetch_add(1, Ordering::SeqCst);
            let tokens = plan.flatten_tokens();
            return Ok(RenderedPrompt {
                text: sentinel_prompt,
                tokens,
                message_boundaries: Vec::new(),
                multimodal_plan: Some(plan),
            });
        }
        let tokens = tokenize_rendered_prompt(&*engine.tokenizer, prompt)?;
        let boundaries = (0..tokens.len()).collect();
        return Ok(RenderedPrompt {
            text: prompt.clone(),
            tokens,
            message_boundaries: boundaries,
            multimodal_plan: None,
        });
    }

    if req.messages.is_empty() {
        let tokens = resolve_prompt_tokens(engine)?;
        PROMPT_TOKENIZE_COUNT.fetch_add(1, Ordering::SeqCst);
        let boundaries = (0..tokens.len()).collect();
        return Ok(RenderedPrompt {
            text: String::new(),
            tokens,
            message_boundaries: boundaries,
            multimodal_plan: None,
        });
    }

    let model_type = engine
        .model
        .config
        .model_type
        .as_deref()
        .unwrap_or_else(|| engine.model.spec().arch.as_str());

    let has_direct_tools =
        req.scoped_tools.as_deref().is_some_and(|s| !s.is_empty()) || !req.tools.is_empty();
    let (staged_arc, staged_choice) = if has_direct_tools || req.tool_choice.is_some() {
        (None, req.tool_choice.clone())
    } else {
        super::staged_tools::peek_staged_tools(req.staged_tools_key)
    };
    let tool_slice: &[flm_agent::ToolSpec] = match req.scoped_tools.as_deref() {
        Some(scoped) if !scoped.is_empty() => scoped,
        _ if !req.tools.is_empty() => &req.tools,
        _ => staged_arc.as_deref().unwrap_or(&[]),
    };
    let effective_tools = if matches!(staged_choice, Some(flm_agent::backend::ToolChoice::None)) {
        Vec::new()
    } else {
        flm_agent::to_tokenizer_tool_specs(tool_slice)
    };
    let has_tools = !effective_tools.is_empty();

    let trimmed = trim_trailing_empty_assistant(&req.messages);
    let base_tpl = match cached_base_template.and_then(|c| c.get_for_engine(engine)) {
        Some(cached) => cached?,
        None => resolve_base_chat_template(engine)?,
    };
    let thinking = resolve_request_thinking_option(&base_tpl, req.enable_thinking);
    let base_template = base_tpl.with_thinking(thinking);
    let raw_chat_messages =
        convert_agent_messages_to_chat_with_format(trimmed, base_template.tool_call_format);
    let (chat_messages, media_attachments) =
        flm_tokenizer::multimodal_plan::substitute_inline_media_markers_in_messages(
            &raw_chat_messages,
        );
    let (template, fallback_base_template) = if has_tools {
        let fallback = base_template.clone();
        (base_template.with_tools(effective_tools), Some(fallback))
    } else {
        (base_template, None)
    };

    if engine.tokenizer.vocab_size()
        > flm_tokenizer::bpe_constants::mock_tokens::MOCK_VOCAB_SIZE as usize
    {
        template
            .style
            .validate_turn_close_in_tokenizer(&*engine.tokenizer)
            .map_err(|e| format!("Chat template tokenizer validation error: {e}"))?;
    }

    let (prefix_messages, trailing_assistant_prefix) = match chat_messages.split_last() {
        Some((last, rest))
            if last.role == flm_tokenizer::ChatRole::Assistant && !rest.is_empty() =>
        {
            (rest, Some(last.text_cow()))
        }
        _ => (chat_messages.as_slice(), None),
    };

    let add_generation_prompt = should_add_generation_prompt(
        req.max_tokens,
        trailing_assistant_prefix.is_some(),
        prefix_messages,
    );

    let mut rendered_text = render_chat_template(&template, prefix_messages, add_generation_prompt)
        .map_err(|e| format!("Chat template render error: {e}"))?;
    if let Some(ref partial_asst) = trailing_assistant_prefix {
        rendered_text.push_str(partial_asst.as_ref());
    }

    super::staged_tools::record_rendered_prompt_diagnostic(
        template.style,
        model_type,
        &rendered_text,
    );

    if !media_attachments.is_empty() {
        let plan = super::chat_conv::lower_sentinel_rendered_prompt_for_engine(
            engine,
            &rendered_text,
            &media_attachments,
        )?;
        PROMPT_TOKENIZE_COUNT.fetch_add(1, Ordering::SeqCst);
        let tokens = plan.flatten_tokens();
        return Ok(RenderedPrompt {
            text: rendered_text,
            tokens,
            message_boundaries: Vec::new(),
            multimodal_plan: Some(plan),
        });
    }

    let mut tokens = tokenize_rendered_prompt(&*engine.tokenizer, &rendered_text)?;

    let effective_template = if let Some(ref base_tpl) = fallback_base_template
        && tokens.len().saturating_add(32) >= engine.model.config.max_position_embeddings
    {
        rendered_text = render_chat_template(base_tpl, prefix_messages, add_generation_prompt)
            .map_err(|e| format!("Chat template render error: {e}"))?;
        if let Some(ref partial_asst) = trailing_assistant_prefix {
            rendered_text.push_str(partial_asst.as_ref());
        }
        tokens = tokenize_rendered_prompt(&*engine.tokenizer, &rendered_text)?;
        base_tpl
    } else {
        &template
    };

    let boundaries = compute_boundaries_from_rendered(
        &*engine.tokenizer,
        effective_template,
        &chat_messages,
        &rendered_text,
        tokens.len(),
    );
    Ok(RenderedPrompt {
        text: rendered_text,
        tokens,
        message_boundaries: boundaries,
        multimodal_plan: None,
    })
}

use crate::{
    error::RuntimeError,
    prefix_cache::{ConfigFingerprint, PrefixMatchDecision},
    session::AnchorSnapshot,
    types::{
        GenerateRequest, PrefixLookup, ReuseOutcome, SessionExecutionMode, SessionId, TokenEvent,
    },
};
/// Ensures all shared model resources (slot pool, residency template, prerouter oracle)
///
/// are attached to the session before prefill or decode execution begins.
pub(crate) fn attach_engine_resources(
    state: &mut SessionState,
    engine: &Engine,
) -> flm_common::Result<()> {
    state.force_cpu = engine.force_cpu;
    state.is_fully_resident = engine.is_fully_resident();
    if state.session_pin_id == 0 {
        state.session_pin_id = flm_stream::next_global_ticket_id();
    }
    if state.shared_residency.is_none()
        && let Some(ref shared) = engine.shared_residency
    {
        state.shared_residency = Some(Arc::clone(shared));
    }
    if state.slot_pool.is_none()
        && let Some(slot_pool) = &engine.slot_pool
    {
        state.slot_pool = Some(Arc::clone(slot_pool));
    }
    if state.io_pool.is_none()
        && let Some(io_pool) = &engine.io_pool
    {
        state.io_pool = Some(Arc::clone(io_pool));
    }
    if let Some(live_residency) = engine.current_residency() {
        state.residency = Some(live_residency.clone());
        if let Some(pool) = &state.slot_pool {
            // The replaced coordinator may still own in-flight expert loads; settle them first.
            if let Some(mut stale) = state.coordinator.take() {
                stale.settle_in_flight_tickets();
                drop(stale);
            }
            let io_pool = if state.is_fully_resident {
                None
            } else {
                state.io_pool.as_ref().map(Arc::clone)
            };
            let mut coordinator = flm_stream::PrefetchCoordinator::with_optional_io(
                live_residency,
                io_pool,
                Arc::clone(pool),
                &engine.stream_options,
            );
            if let Some(ref shared) = state.shared_residency {
                coordinator.set_shared_residency(Arc::clone(shared), state.session_pin_id);
            }
            coordinator.set_prefetch_depth(engine.stream_options.prefetch_depth);
            state.coordinator = Some(coordinator);
        }
    }
    if state.oracle.is_none() {
        if let Some(oracle) = &engine.oracle {
            state.oracle = Some(oracle.clone());
        } else if let Some(oracle) =
            flm_engine::stream_init::build_default_oracle_for_model(&engine.model)
        {
            state.oracle = Some(oracle);
        }
    }
    let had_gpu_state = state.gpu_state.is_some();
    let had_device_kv = state.model_state.has_device_allocation();
    let gpu_shared_across_sessions = state
        .gpu_state
        .as_ref()
        .is_some_and(|gpu| Arc::strong_count(gpu) > 2);
    if !state.force_cpu && (!had_gpu_state || gpu_shared_across_sessions) {
        if gpu_shared_across_sessions {
            state.detach_device_state();
        }
        state.ensure_gpu_state(&engine.model)?;
    }
    let needs_full_device_sync = !had_gpu_state || !had_device_kv || gpu_shared_across_sessions;
    if !state.force_cpu && state.step > 0 && needs_full_device_sync {
        state.model_state.sync_to_device()?;
        if let Some(ref gpu) = state.gpu_state
            && let Some(hidden) = state
                .model_state
                .current_hidden_slice(engine.model.config.hidden_size)
            && !hidden.is_empty()
        {
            gpu.h_buf.write(hidden).map_err(|err| {
                flm_common::Error::Compute(format!(
                    "Failed to sync GPU h_buf from cached host hidden state: {err}"
                ))
            })?;
        }
        state.clear_device_state_dirty();
    } else if !state.force_cpu
        && state.step > 0
        && !state.is_device_state_dirty()
        && let Some(ref gpu) = state.gpu_state
        && let Some(hidden) = state
            .model_state
            .current_hidden_slice(engine.model.config.hidden_size)
        && !hidden.is_empty()
    {
        gpu.h_buf.write(hidden).map_err(|err| {
            flm_common::Error::Compute(format!(
                "Failed to sync GPU h_buf from clean host hidden state: {err}"
            ))
        })?;
    }
    if state.coordinator.is_none() && !state.force_cpu {
        flm_engine::decode::helpers::ensure_streaming_resources(&engine.model, state);
    }
    if !state.force_cpu
        && let (Some(gpu), Some(res)) = (&state.gpu_state, state.residency.as_ref())
    {
        gpu.sync_residency_lut_full(res.device_lut())?;
    }
    Ok(())
}

pub(crate) fn fresh_session_state(engine: &Engine) -> flm_common::Result<(SessionState, Vec<f32>)> {
    let mut fresh = SessionState::for_model_with_policy(&engine.model, &engine.policy);
    fresh.force_cpu = engine.force_cpu;
    fresh.configure_iswa_ring_layouts(&engine.model, 0, false);
    fresh.assert_kv_budget_parity(&engine.model, &engine.policy);
    attach_engine_resources(&mut fresh, engine)?;
    let init_logits = vec![0.0f32; engine.model.config.vocab_size];
    Ok((fresh, init_logits))
}

/// Half-window size (±16 tokens) decoded for divergence diagnostics logging (`L153.F.2`).
pub const DIVERGENCE_WINDOW_HALF_SIZE: usize = 16;

fn record_and_log_divergence(
    ctx: &WorkerContext<'_>,
    req: &GenerateRequest,
    prompt_tokens: &[u32],
    message_boundaries: &[usize],
    divergence_index: u32,
    cached_window: &[u32],
) -> Role {
    let role = resolve_divergence_role(&req.messages, message_boundaries, divergence_index);
    ctx.stats.record_prefix_divergence(role);

    let win_start = (divergence_index as usize).saturating_sub(DIVERGENCE_WINDOW_HALF_SIZE);
    let win_end_prompt =
        (divergence_index as usize + DIVERGENCE_WINDOW_HALF_SIZE).min(prompt_tokens.len());
    let prompt_window = prompt_tokens.get(win_start..win_end_prompt).unwrap_or(&[]);
    let prompt_decoded = match ctx.engine.tokenizer.decode(prompt_window, false) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to decode prompt divergence window");
            String::new()
        }
    };
    let cached_decoded = match ctx.engine.tokenizer.decode(cached_window, false) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to decode cached divergence window");
            String::new()
        }
    };

    tracing::debug!(
        divergence_index,
        divergence_role = role.as_str(),
        prompt_window_token_ids = ?prompt_window,
        prompt_window_decoded = %prompt_decoded,
        cached_window_token_ids = ?cached_window,
        cached_window_decoded = %cached_decoded,
        "Prefix cache divergence detected"
    );

    role
}

pub(super) fn resolve_decision_reused_len(
    spec: &flm_common::ModelSpec,
    decision: PrefixMatchDecision,
    state: &mut SessionState,
    prompt_len: usize,
) -> usize {
    match decision {
        PrefixMatchDecision::Truncatable { common } => {
            let target = common.min(prompt_len.saturating_sub(1));
            if state.step > target {
                crate::prefix_cache::truncate_pure_attention_session_to_prefix(spec, state, target);
            }
            target
        }
        _ => decision.reused_tokens().map_or(0, |t| t.get() as usize),
    }
}

fn snapshot_pinned_divergence_window(
    ctx: &WorkerContext<'_>,
    pinned_id: &SessionId,
    prompt_tokens: &[u32],
) -> (Option<(u32, usize)>, Vec<u32>) {
    let Some(entry) = ctx.session_registry.get(pinned_id) else {
        return (None, Vec::new());
    };
    let cached = entry.token_history();
    if cached.is_empty() {
        return (None, Vec::new());
    }
    let diff_u32 = crate::prefix_cache::first_divergence_index(cached, prompt_tokens);
    let diff_idx = diff_u32 as usize;
    let win_start = diff_idx.saturating_sub(DIVERGENCE_WINDOW_HALF_SIZE);
    let win_end = (diff_idx.saturating_add(DIVERGENCE_WINDOW_HALF_SIZE)).min(cached.len());
    let window = cached.get(win_start..win_end).unwrap_or(&[]).to_vec();
    (Some((diff_u32, cached.len())), window)
}

fn restore_pinned_anchor_if_needed(
    ctx: &mut WorkerContext<'_>,
    pinned_id: &SessionId,
    outcome_is_anchor: bool,
    outcome_device_slot: Option<usize>,
    expected_reused: usize,
    prompt_tokens: &[u32],
    (state, logits, anchors): (&mut SessionState, &mut [f32], &[AnchorSnapshot]),
) -> flm_common::Result<bool> {
    if !outcome_is_anchor {
        return Ok(true);
    }
    let Some(slot_idx) = outcome_device_slot else {
        state.detach_device_state();
        ctx.session_registry.demote_hot_session(pinned_id);
        return Ok(true);
    };
    let expected_prefix = prompt_tokens.get(..expected_reused).unwrap_or(&[]);
    let slot_valid = state
        .gpu_state
        .as_ref()
        .is_some_and(|gpu| match gpu.anchor_ring() {
            Ok(ring) => ring.slot(slot_idx).is_some_and(|s| {
                s.is_valid
                    && s.step == expected_reused
                    && s.token_history.as_slice() == expected_prefix
            }),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Failed to lock anchor_ring during pinned anchor restore"
                );
                false
            }
        });
    if slot_valid {
        state.restore_device_anchor(slot_idx, logits)?;
        Ok(true)
    } else {
        Ok(super::slice::try_restore_gpu_rollback_anchor(
            state,
            expected_reused,
            logits,
            anchors,
        ))
    }
}

fn classify_divergent_miss_outcome(
    ctx: &WorkerContext<'_>,
    req: &GenerateRequest,
    decision: PrefixMatchDecision,
    prompt_tokens: &[u32],
    message_boundaries: &[usize],
    divergence_info: Option<(u32, usize)>,
    cached_window: &[u32],
) -> ReuseOutcome {
    match decision {
        PrefixMatchDecision::Divergent { matched, total } => {
            let m = divergence_info.map_or_else(|| matched.get(), |(d, _)| d);
            let tot = total.get() as usize;
            if prompt_tokens.len() == m as usize && prompt_tokens.len() < tot {
                ReuseOutcome::Truncated { common: m }
            } else {
                let role = record_and_log_divergence(
                    ctx,
                    req,
                    prompt_tokens,
                    message_boundaries,
                    m,
                    cached_window,
                );
                ReuseOutcome::Miss {
                    divergence_index: m,
                    divergence_role: role,
                }
            }
        }
        PrefixMatchDecision::Miss if divergence_info.is_some() => {
            let (m, _) = divergence_info.unwrap_or((0, 0));
            let role = record_and_log_divergence(
                ctx,
                req,
                prompt_tokens,
                message_boundaries,
                m,
                cached_window,
            );
            ReuseOutcome::Miss {
                divergence_index: m,
                divergence_role: role,
            }
        }
        _ => ReuseOutcome::Cold,
    }
}

pub(super) fn resolve_pinned_session_state(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    pinned_id: &SessionId,
    fp: ConfigFingerprint,
    prompt_tokens: &[u32],
    message_boundaries: &[usize],
) -> flm_common::Result<ResolvedSessionWithMetrics> {
    let lookup_start = Instant::now();
    let effective_min_reused = if ctx
        .session_registry
        .get(pinned_id)
        .is_some_and(|e| !prompt_tokens.is_empty() && e.token_history() == prompt_tokens)
    {
        TokenCount::new(1)
    } else {
        ctx.options.prefix_cache.min_reused_tokens
    };
    let (outcome, metrics) = ctx
        .session_registry
        .check_pinned_session_match_take_for_spec(
            ctx.engine.model.spec(),
            pinned_id,
            &req.scope,
            fp,
            prompt_tokens,
            effective_min_reused,
        );
    tracing::trace!(?metrics, "Resolved pinned session match via take");
    let mut lookup_dur = lookup_start.elapsed().max(Duration::from_nanos(1));

    if (outcome.decision.is_extension() || outcome.decision.is_truncatable())
        && let Some((mut state, mut logits)) = outcome.state
    {
        let restore_start = Instant::now();
        let anchors = ctx.session_registry.take_anchors(pinned_id);
        let expected_reused = outcome
            .decision
            .reused_tokens()
            .map_or(0, |t| t.get() as usize);
        if restore_pinned_anchor_if_needed(
            ctx,
            pinned_id,
            outcome.is_anchor,
            outcome.device_slot,
            expected_reused,
            prompt_tokens,
            (&mut state, &mut logits, &anchors),
        )? {
            let reused = resolve_decision_reused_len(
                ctx.engine.model.spec(),
                outcome.decision,
                &mut state,
                prompt_tokens.len(),
            );
            attach_engine_resources(&mut state, ctx.engine)?;
            let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
            ctx.session_registry.clear_yield(pinned_id);
            ctx.stats.record_prefix_reuse(reused as u64);
            let reuse_outcome =
                if let PrefixMatchDecision::Truncatable { common } = outcome.decision {
                    ReuseOutcome::Truncated {
                        common: saturate_u32(common),
                    }
                } else if outcome.is_anchor {
                    ReuseOutcome::AnchorRestore {
                        anchor_position: saturate_u32(reused),
                    }
                } else if reused > 0 {
                    ReuseOutcome::Extension
                } else {
                    ReuseOutcome::Cold
                };
            return Ok(ResolvedSessionWithMetrics::new(
                ResolvedInitialState::new(state, logits, reused, pinned_id.clone(), anchors, fp),
                lookup_dur,
                restore_dur,
                reuse_outcome,
            ));
        }
        flm_engine::prefill::chunked::release_session_slot_pins(&mut state);
        ctx.session_registry.restore_anchors(pinned_id, anchors);
    }
    {
        let restore_start = Instant::now();
        if let Some(restored) = crate::checkpoint::try_restore_divergent_pinned_session(
            ctx,
            pinned_id,
            &req.scope,
            fp,
            prompt_tokens,
            outcome.decision,
        )? {
            let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
            let anchor_position = saturate_u32(restored.reused_len);
            return Ok(ResolvedSessionWithMetrics::new(
                restored,
                lookup_dur,
                restore_dur,
                ReuseOutcome::AnchorRestore { anchor_position },
            ));
        }
        let (divergence_info, cached_window) =
            snapshot_pinned_divergence_window(ctx, pinned_id, prompt_tokens);
        let removed_ckpts = crate::checkpoint::take_scoped_session_ctx_checkpoints(
            ctx.session_registry.registry_id(),
            &req.scope,
            pinned_id,
        );
        drop(removed_ckpts);
        if ctx.session_registry.evict(pinned_id) {
            tracing::debug!(session_id = %pinned_id, "Evicted divergent pinned session state");
        }
        if ctx.options.prefix_cache.lookup != PrefixLookup::PinnedOnly {
            let shared_start = Instant::now();
            let shared_outcome = ctx.session_registry.find_prefix_match_for_spec(
                ctx.engine.model.spec(),
                &req.scope,
                fp,
                prompt_tokens,
                ctx.options.prefix_cache.min_reused_tokens,
            );
            lookup_dur += shared_start.elapsed().max(Duration::from_nanos(1));
            if (shared_outcome.decision.is_extension() || shared_outcome.decision.is_truncatable())
                && let Some((mut state, logits)) = shared_outcome.state
            {
                let restore_start = Instant::now();
                state.detach_device_state();
                demote_other_hot_sessions_for(ctx, req, pinned_id);
                let reused = resolve_decision_reused_len(
                    ctx.engine.model.spec(),
                    shared_outcome.decision,
                    &mut state,
                    prompt_tokens.len(),
                );
                attach_engine_resources(&mut state, ctx.engine)?;
                let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
                ctx.stats.record_prefix_reuse(reused as u64);
                let reuse_outcome =
                    if let PrefixMatchDecision::Truncatable { common } = shared_outcome.decision {
                        ReuseOutcome::Truncated {
                            common: saturate_u32(common),
                        }
                    } else {
                        ReuseOutcome::CrossSessionFork
                    };
                return Ok(ResolvedSessionWithMetrics::new(
                    ResolvedInitialState::new(
                        state,
                        logits,
                        reused,
                        pinned_id.clone(),
                        Vec::new(),
                        fp,
                    ),
                    lookup_dur,
                    restore_dur,
                    reuse_outcome,
                ));
            }
        }
        ctx.stats.record_prefix_miss();
        let restore_start = Instant::now();
        demote_other_hot_sessions_for(ctx, req, pinned_id);
        let (fresh, logits) = fresh_session_state(ctx.engine)?;
        let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
        let reuse_outcome = classify_divergent_miss_outcome(
            ctx,
            req,
            outcome.decision,
            prompt_tokens,
            message_boundaries,
            divergence_info,
            &cached_window,
        );
        Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(fresh, logits, 0, pinned_id.clone(), Vec::new(), fp),
            lookup_dur,
            restore_dur,
            reuse_outcome,
        ))
    }
}

mod session_resolve;

pub(super) use session_resolve::demote_other_hot_sessions_for;
pub(crate) use session_resolve::resolve_initial_session_state;

pub use super::policy::EphemeralPrefixPolicy;

fn capture_prior_cpu_rollback_snapshot(
    session: &mut SessionState,
    is_gpu_session: bool,
    session_id: &SessionId,
    reused_len: usize,
    logits: &[f32],
    anchors: &[AnchorSnapshot],
) -> Option<(SessionState, Vec<f32>, Vec<AnchorSnapshot>)> {
    let had_prior_state = (reused_len > 0 || session.step > 0) && !is_gpu_session;
    if !had_prior_state {
        return None;
    }
    match session.try_snapshot_mut() {
        Ok(snap) => Some((snap, logits.to_vec(), anchors.to_vec())),
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_id = %session_id,
                "Failed to capture prior snapshot in prepare_session_state"
            );
            None
        }
    }
}

fn bind_lora_and_resolve_initial_state(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    turn_id: &TurnId,
    rendered_prompt: &RenderedPrompt,
    event_tx: &mpsc::Sender<TokenEvent>,
) -> Option<(crate::lora::LoraTurnBinding, ResolvedSessionWithMetrics)> {
    if let Some(ref plan) = rendered_prompt.multimodal_plan
        && let Err(rt_err) =
            super::chat_conv::validate_multimodal_plan_for_model(&ctx.engine.model, plan)
    {
        ctx.finish_in_flight();
        emit_failed_error(event_tx, rt_err);
        return None;
    }
    let lora_binding = match ctx
        .lora_manager
        .bind_for_request(&ctx.engine.model, req.lora_adapters.as_deref())
    {
        Ok(binding) => binding,
        Err(err) => {
            ctx.finish_in_flight();
            emit_failed_error(event_tx, RuntimeError::InvalidRequest(err.to_string()));
            return None;
        }
    };
    match resolve_initial_session_state(
        ctx,
        req,
        turn_id,
        &rendered_prompt.tokens,
        &rendered_prompt.message_boundaries,
    ) {
        Ok(res) => Some((lora_binding, res)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize session state in prepare_session_state");
            ctx.finish_in_flight();
            let rt_err = match err {
                flm_common::Error::Config(msg) | flm_common::Error::InvalidShape(msg) => {
                    RuntimeError::InvalidRequest(msg)
                }
                other => RuntimeError::from(other),
            };
            emit_failed_error(event_tx, rt_err);
            None
        }
    }
}

fn prefill_prepared_text_slices(
    ctx: &WorkerContext<'_>,
    anchor_params: &AnchorPrefillParams<'_>,
    session_id: &SessionId,
    (session, logits): (&mut SessionState, &mut [f32]),
    anchors: &mut Vec<AnchorSnapshot>,
    ctx_checkpoints: &mut Vec<crate::checkpoint::ContextCheckpoint>,
) -> Option<usize> {
    let current_offset = crate::checkpoint::prefill_with_anchor_boundaries(
        ctx,
        anchor_params,
        session,
        logits,
        anchors,
        ctx_checkpoints,
    )?;
    let remaining_tokens = anchor_params
        .prompt_tokens
        .get(current_offset..)
        .unwrap_or(&[]);
    crate::context_compaction::maybe_compact_overflowing_session(
        &ctx.engine.model,
        session,
        session_id,
        remaining_tokens.len(),
        anchor_params.boundary_indices,
    );
    let mut lora_scratch = crate::lora::LoraEvalScratch::new();
    anchor_params
        .lora_binding
        .prepare_scratch(ctx.engine.model.config.hidden_size, &mut lora_scratch);
    if !prefill_prompt_slice_with_lora(
        ctx.engine,
        LoraSlicePrefill {
            binding: anchor_params.lora_binding,
            full_prompt_tokens: anchor_params.prompt_tokens,
            slice_start_pos: current_offset,
            tokens: remaining_tokens,
        },
        session,
        logits,
        &mut lora_scratch,
        anchor_params.event_tx,
        anchor_params.cancel_token,
    ) {
        return None;
    }
    session.token_history.clear();
    session
        .token_history
        .extend_from_slice(anchor_params.prompt_tokens);
    Some(remaining_tokens.len())
}

pub(crate) fn prepare_session_state(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    turn_id: &TurnId,
    rendered_prompt: &RenderedPrompt,
    prepare_dur: Duration,
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
) -> Option<PreparedSessionOutcome> {
    let prompt_tokens = &rendered_prompt.tokens;
    let (lora_binding, resolved_with_metrics) =
        bind_lora_and_resolve_initial_state(ctx, req, turn_id, rendered_prompt, event_tx)?;
    let lookup_dur = resolved_with_metrics.prefix_lookup_dur;
    let restore_dur = resolved_with_metrics.restore_dur;
    let reuse_outcome = resolved_with_metrics.reuse_outcome.clone();
    let resolved = resolved_with_metrics.state;
    let mut session = resolved.session;
    session.set_cpu_logits_required(true);
    let mut logits = resolved.logits;
    let mut reused_len = resolved.reused_len;
    super::chat_conv::log_prefix_reuse(
        &req.messages,
        &rendered_prompt.message_boundaries,
        &reuse_outcome,
        req.enable_thinking,
        reused_len,
        prompt_tokens.len(),
    );
    let session_id = resolved.session_id;
    let mut anchors = resolved.existing_anchors;
    let fp = resolved.fingerprint;

    demote_other_hot_sessions_for(ctx, req, &session_id);

    let prefill_start = Instant::now();
    let prefill_compiles_before = gpu_compute::device::pipeline_compiles_total();
    let prefill_host_syncs_before = flm_engine::prefill_host_syncs_total();
    let is_gpu_session = !session.force_cpu
        && !ctx.engine.force_cpu
        && crate::backend::resolve_engine_execution_path(ctx.engine)
            != flm_agent::ExecutionPath::CpuReference;
    let mut prior_snap = capture_prior_cpu_rollback_snapshot(
        &mut session,
        is_gpu_session,
        &session_id,
        reused_len,
        &logits,
        &anchors,
    );
    let mut prior_gpu_meta =
        super::slice::capture_prior_gpu_rollback_meta(&mut session, reused_len, &logits, &anchors);
    let max_anchors = resolve_max_anchors(ctx, req.mode, is_gpu_session);
    let boundary_indices = resolve_effective_boundary_indices(
        ctx,
        req,
        &rendered_prompt.message_boundaries,
        max_anchors,
        reused_len,
    );

    let reg_id = ctx.session_registry.registry_id();
    let mut ctx_checkpoints = if req.mode == SessionExecutionMode::Anonymous {
        Vec::new()
    } else {
        crate::checkpoint::take_scoped_session_ctx_checkpoints(reg_id, &req.scope, &session_id)
    };

    let mut effective_prompt_tokens_owned: Option<Vec<u32>> = None;
    let prefill_res: Option<usize> =
        if let Some(ref multimodal_plan) = rendered_prompt.multimodal_plan {
            // Keep `prior_snap`, `prior_gpu_meta`, `anchors`, and `ctx_checkpoints` intact until
            // multimodal validation & prefill succeed so Turn-2 failures roll back cleanly to
            // Turn 1's valid cached KV state (`P1-3`).
            match super::chat_conv::prefill_multimodal_prompt_plan(
                ctx.engine,
                multimodal_plan,
                &mut session,
                &mut logits,
            ) {
                Ok(()) => {
                    reused_len = 0;
                    anchors.clear();
                    ctx_checkpoints.clear();
                    prior_snap = None;
                    prior_gpu_meta = None;
                    let expanded = session.token_history.clone();
                    let len = expanded.len();
                    effective_prompt_tokens_owned = Some(expanded);
                    Some(len)
                }
                Err(rt_err) => {
                    emit_failed_error(event_tx, rt_err);
                    None
                }
            }
        } else {
            prefill_prepared_text_slices(
                ctx,
                &AnchorPrefillParams {
                    prompt_tokens,
                    boundary_indices: &boundary_indices,
                    max_anchors,
                    reused_len,
                    lora_binding: &lora_binding,
                    event_tx,
                    cancel_token,
                },
                &session_id,
                (&mut session, &mut logits),
                &mut anchors,
                &mut ctx_checkpoints,
            )
        };
    let Some(remaining_tokens_len) = prefill_res else {
        abort_prepare_and_finish_in_flight(
            ctx,
            PrepareAbortSpec {
                scope: &req.scope,
                session_id: &session_id,
                fp,
                session,
                ctx_checkpoints,
                prior: (prior_snap, prior_gpu_meta),
                event_tx,
                emit_cancel_done: rendered_prompt.multimodal_plan.is_none()
                    && cancel_token.load(Ordering::Acquire),
            },
        );
        return None;
    };
    let heal_prompt_tokens = effective_prompt_tokens_owned
        .as_ref()
        .unwrap_or(prompt_tokens);
    match super::logits_guard::heal_first_step_logits(
        ctx,
        req,
        (heal_prompt_tokens, rendered_prompt.multimodal_plan.as_ref()),
        &mut session,
        &mut logits,
        event_tx,
        cancel_token,
    ) {
        None => {
            abort_prepare_and_finish_in_flight(
                ctx,
                PrepareAbortSpec {
                    scope: &req.scope,
                    session_id: &session_id,
                    fp,
                    session,
                    ctx_checkpoints,
                    prior: (prior_snap, prior_gpu_meta),
                    event_tx,
                    emit_cancel_done: cancel_token.load(Ordering::Acquire),
                },
            );
            return None;
        }
        Some(true) => {
            tracing::warn!(session_id = %session_id, reused_len, "Discarded reused/restored session state after unusable logits; served from a fresh prefill");
            reused_len = 0;
            anchors.clear();
            ctx_checkpoints.clear();
            prior_snap = None;
            prior_gpu_meta = None;
            if rendered_prompt.multimodal_plan.is_some() {
                effective_prompt_tokens_owned = Some(session.token_history.clone());
            } else {
                session.token_history.clone_from(prompt_tokens);
            }
        }
        Some(false) => {}
    }
    let effective_prompt_tokens = effective_prompt_tokens_owned
        .as_ref()
        .unwrap_or(prompt_tokens);
    finalize_prepared_session(
        ctx,
        FinalizePreparedSessionArgs {
            mode: req.mode,
            scope: &req.scope,
            max_anchors,
            remaining_tokens_len,
            prompt_tokens: effective_prompt_tokens,
            event_tx,
            telemetry: PreparedPrefillTelemetry {
                prefill_start,
                prepare_dur,
                lookup_dur,
                restore_dur,
                reuse_outcome,
                prompt_len: effective_prompt_tokens.len(),
                reused_len,
                boundary_indices: &boundary_indices,
                prefill_compiles_before,
                prefill_host_syncs_before,
            },
            outcome: PreparedSessionOutcome {
                session,
                logits,
                session_id,
                anchors,
                reused_len,
                fp,
                prior_snapshot: prior_snap,
                prior_gpu_meta,
            },
            ctx_checkpoints,
        },
    )
}

#[cfg(test)]
mod tests;

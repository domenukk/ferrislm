//! Token decode loop execution, token emission, and sampling.

#![forbid(unsafe_code)]

mod events;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub(crate) use events::{
    LoraSlicePrefill, emit_cancelled_done, emit_done_event, emit_failed_error,
    emit_worker_panic_error, prefill_prompt_slice, prefill_prompt_slice_with_lora,
    send_event_bounded,
};
use flm_common::TokenId;
use flm_engine::{Engine, SessionState};
use tokio::sync::mpsc;

use super::reasoning_governor::{
    DecodeStream, ModelParamShape, PROMPT_TAIL_PROBE_TOKENS, ReasoningGovernor,
    resolve_reasoning_budget, streaming_reasoning_cap, think_pair_opened_by_prompt_tail,
};
use crate::{
    config::{DEFAULT_CLIENT_SEND_TIMEOUT, DEFAULT_MAX_NEW_TOKENS},
    error::RuntimeError,
    stats::StatsCollector,
    types::{FinishReason, GenerateRequest, TokenEvent},
};

/// Telemetry options and instrumentation collector for the decode loop.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeTelemetry<'a> {
    /// Optional stats collector to record decode steps and token metrics.
    pub stats: Option<&'a StatsCollector>,
    /// Target telemetry frame emission frequency in Hertz (0 = disabled).
    pub stats_hz: u32,
}

impl<'a> DecodeTelemetry<'a> {
    /// Telemetry disabled.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            stats: None,
            stats_hz: 0,
        }
    }

    /// Telemetry enabled with the given collector and frequency.
    #[must_use]
    pub const fn enabled(stats: &'a StatsCollector, stats_hz: u32) -> Self {
        Self {
            stats: Some(stats),
            stats_hz,
        }
    }
}

pub(crate) struct DecodeSliceArgs<'a> {
    pub(crate) engine: &'a Engine,
    pub(crate) req: &'a GenerateRequest,
    pub(crate) session: &'a mut SessionState,
    pub(crate) logits: &'a mut [f32],
    pub(crate) event_tx: &'a mpsc::Sender<TokenEvent>,
    pub(crate) cancel_token: &'a Arc<AtomicBool>,
    pub(crate) slice_tokens: usize,
    pub(crate) max_tokens: usize,
    pub(crate) stream_decoder: &'a mut DecodeStream,
    pub(crate) lora_manager: Option<&'a crate::lora::AdapterHotSwapManager>,
}

/// Sampling options requested by `req`, leaving `seed` unresolved until [`SamplingOptions::with_resolved_seed`].
///
/// Precedence resolution (`request -> user -> model_defaults`) is performed upstream by
/// [`flm_common::SamplingPolicy::resolve`] in [`crate::backend::LocalBackend::translate_agent_generate_request`] (`L114.B.2`).
pub(crate) const fn request_sampling_options(
    req: &GenerateRequest,
) -> flm_engine::sampling::SamplingOptions {
    let mut opts = flm_engine::sampling::SamplingOptions {
        temperature: req.temperature,
        top_k: req.top_k,
        top_p: req.top_p,
        min_p: req.min_p,
        typical_p: req.typical_p,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        greedy: req.greedy,
        ..flm_engine::sampling::SamplingOptions::greedy()
    };
    if let Some(tau) = req.mirostat_tau {
        opts.mirostat_v2 = Some(flm_common::sampling::MirostatV2Config { tau, eta: 0.1 });
    }
    opts
}

/// Resolve the tokenizer's EOS id via [`Engine::eos_token_id`], failing the request loudly when
/// the tokenizer declares none.
pub(crate) fn resolve_request_eos(
    engine: &Engine,
    event_tx: &mpsc::Sender<TokenEvent>,
) -> Result<u32, FinishReason> {
    engine.eos_token_id().map_err(|err| {
        tracing::error!(error = %err, "Refusing generation without an EOS token");
        emit_failed_error(event_tx, RuntimeError::Engine(err.to_string()));
        FinishReason::Error
    })
}

/// Emit the bytes still buffered in the UTF-8 stream decoder after the last token as a final delta
/// tagged with the EOS id.
pub(crate) fn emit_decoder_tail(
    engine: &Engine,
    tail: String,
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &AtomicBool,
) {
    if tail.is_empty() {
        return;
    }
    let Ok(eos_id) = resolve_request_eos(engine, event_tx) else {
        return;
    };
    let delta_event = TokenEvent::Delta {
        text: tail,
        token: TokenId::new(eos_id),
        logprob: None,
    };
    if let Err(send_err) = send_event_with_backpressure(
        event_tx,
        delta_event,
        cancel_token,
        DEFAULT_CLIENT_SEND_TIMEOUT,
    ) {
        tracing::trace!(error = %send_err, "Client receiver dropped when emitting tail token");
    }
}

/// Send a token event with bounded backpressure wait and cancellation checking.
pub(crate) fn send_event_with_backpressure(
    event_tx: &mpsc::Sender<TokenEvent>,
    event: TokenEvent,
    cancel_token: &AtomicBool,
    timeout: Duration,
) -> Result<(), FinishReason> {
    if cancel_token.load(Ordering::Relaxed) {
        return Err(FinishReason::Cancelled);
    }
    let mut cur_event = match event_tx.try_send(event) {
        Ok(()) => return Ok(()),
        Err(mpsc::error::TrySendError::Closed(_)) => return Err(FinishReason::Cancelled),
        Err(mpsc::error::TrySendError::Full(unsent)) => unsent,
    };
    let start = Instant::now();
    loop {
        if cancel_token.load(Ordering::Relaxed) {
            return Err(FinishReason::Cancelled);
        }
        match event_tx.try_send(cur_event) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(FinishReason::Cancelled);
            }
            Err(mpsc::error::TrySendError::Full(unsent)) => {
                cur_event = unsent;
                if start.elapsed() >= timeout {
                    tracing::warn!("Client channel send timed out under backpressure");
                    return Err(FinishReason::Cancelled);
                }
                std::thread::yield_now();
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }
}

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";

std::thread_local! {
    static DECODE_TOKEN_BYTES_SCRATCH: std::cell::RefCell<Vec<u8>> =
        std::cell::RefCell::new(Vec::with_capacity(32));
}

/// Approximate parameter-count shape of `engine`'s model for reasoning budget sizing.
fn model_param_shape(engine: &Engine) -> ModelParamShape {
    let cfg = &engine.model.config;
    ModelParamShape {
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        num_layers: cfg.num_hidden_layers,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        num_experts: cfg.num_experts,
        moe_intermediate_size: cfg.moe_intermediate_size,
        num_shared_experts: cfg.num_shared_experts,
        shared_expert_intermediate_size: cfg.moe_shared_expert_intermediate_size,
        first_k_dense: cfg.first_k_dense_replace,
    }
}

/// Build the per-request [`ReasoningGovernor`].
///
/// Only explicit non-thinking requests (`enable_thinking == Some(false)`) get an inert governor.
/// Both explicit thinking (`Some(true)`) and auto mode (`None`) compute a budget via
/// [`resolve_reasoning_budget`] of `req.reasoning_budget`, the model-size default, and
/// `max_tokens` (capped by [`streaming_reasoning_cap`] when applicable); the governor starts
/// inside the think block when the trailing prompt tokens in `prompt_history` end with a
/// supported open marker, and otherwise waits for the model to open one on its own.
pub(crate) fn build_reasoning_governor(
    engine: &Engine,
    req: &GenerateRequest,
    prompt_history: &[u32],
    max_tokens: usize,
) -> ReasoningGovernor {
    if req.enable_thinking == Some(false) {
        return ReasoningGovernor::inert();
    }
    let params = model_param_shape(engine).estimate_total_params();
    let mut budget = resolve_reasoning_budget(req.reasoning_budget, params, max_tokens);
    if req.reasoning_budget.is_none() && (!engine.is_fully_resident() || engine.force_cpu) {
        budget = budget.min(streaming_reasoning_cap(
            engine.force_cpu,
            params,
            !req.tools.is_empty(),
        ));
    }
    let tail_start = prompt_history
        .len()
        .saturating_sub(PROMPT_TAIL_PROBE_TOKENS);
    let tail = if let Some(slice) = prompt_history.get(tail_start..) {
        slice
    } else {
        tracing::debug!(
            tail_start,
            history_len = prompt_history.len(),
            "Prompt tail slice start out of bounds; using full history"
        );
        prompt_history
    };
    let mut tail_bytes = Vec::new();
    let opened_pair = match engine.tokenizer.decode_into(
        tail,
        flm_tokenizer::DecodeOptions::KEEP_SPECIAL,
        &mut tail_bytes,
    ) {
        Ok(()) => think_pair_opened_by_prompt_tail(&String::from_utf8_lossy(&tail_bytes)),
        Err(err) => {
            tracing::debug!(error = %err, "Prompt tail decode failed; awaiting model think open");
            None
        }
    };
    tracing::debug!(
        budget,
        params,
        prompt_opened_think = opened_pair.is_some(),
        "Configured reasoning governor"
    );
    opened_pair.map_or_else(
        || ReasoningGovernor::awaiting_open(budget),
        |pair| ReasoningGovernor::inside_think(pair, budget),
    )
}

/// Feed `token` to the request's reasoning governor (configuring it on the first token) and queue
/// the think-close marker tokens when the reasoning budget or loop guard trips.
fn govern_reasoning(args: &mut DecodeSliceArgs<'_>, token: u32, text: &str) {
    let engine = args.engine;
    if !args.stream_decoder.is_governor_configured() {
        let governor = build_reasoning_governor(
            engine,
            args.req,
            &args.session.token_history,
            args.max_tokens,
        );
        args.stream_decoder.configure_governor(governor);
    }
    let forced = args
        .stream_decoder
        .observe_and_queue_close(token, text, |close_text| {
            match engine
                .tokenizer
                .encode_with_options(close_text, flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION)
            {
                Ok(tokens) => Some(tokens),
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to encode think-close marker; reasoning continues");
                    None
                }
            }
        });
    if let Some(reason) = forced {
        let (reasoning_tokens, budget) = args
            .stream_decoder
            .governor()
            .map_or((0, 0), |g| (g.reasoning_tokens(), g.budget()));
        tracing::info!(
            ?reason,
            reasoning_tokens,
            budget,
            "Reasoning governor force-closed the think block"
        );
    }
}

/// Emit `token` to the client stream. Sampled tokens are classified by the reasoning governor;
/// `forced` tokens (the governor's own think-close marker) are engine output and only emitted.
pub(crate) fn emit_decoded_step_token(
    args: &mut DecodeSliceArgs<'_>,
    token: u32,
    forced: bool,
) -> Result<(), FinishReason> {
    let engine = args.engine;
    let stream_decoder = &mut *args.stream_decoder;
    let event_tx = args.event_tx;
    let cancel_token: &AtomicBool = args.cancel_token;
    let token_str = DECODE_TOKEN_BYTES_SCRATCH.with(|cell| -> Result<String, FinishReason> {
        let mut buf = cell.borrow_mut();
        buf.clear();
        if let Err(err) = engine.tokenizer.decode_into(
            std::slice::from_ref(&token),
            flm_tokenizer::DecodeOptions::KEEP_SPECIAL,
            &mut buf,
        ) {
            let runtime_err = RuntimeError::Engine(format!("Token decode error: {err}"));
            let sent = send_event_bounded(
                event_tx,
                TokenEvent::Failed(runtime_err),
                Some(cancel_token),
            );
            tracing::trace!(sent, "Emitted token decode error event");
            return Err(FinishReason::Error);
        }
        Ok(stream_decoder.push_bytes(&buf))
    })?;
    if !forced {
        govern_reasoning(args, token, &token_str);
    }
    if token_str.is_empty() {
        return Ok(());
    }

    if token_str.as_bytes().contains(&b'<')
        && token_str.contains(THINK_OPEN_TAG)
        && token_str.contains(THINK_CLOSE_TAG)
    {
        let mut cursor = token_str.as_str();
        while let Some(open_idx) = cursor.find(THINK_OPEN_TAG) {
            let before = &cursor[..open_idx];
            if !before.is_empty() {
                send_event_with_backpressure(
                    event_tx,
                    TokenEvent::Delta {
                        text: before.to_owned(),
                        token: TokenId::new(token),
                        logprob: None,
                    },
                    cancel_token,
                    DEFAULT_CLIENT_SEND_TIMEOUT,
                )?;
            }
            let after_open = &cursor[open_idx + THINK_OPEN_TAG.len()..];
            if let Some(close_idx) = after_open.find(THINK_CLOSE_TAG) {
                let reasoning = &after_open[..close_idx];
                if !reasoning.is_empty() {
                    send_event_with_backpressure(
                        event_tx,
                        TokenEvent::reasoning(reasoning),
                        cancel_token,
                        DEFAULT_CLIENT_SEND_TIMEOUT,
                    )?;
                }
                cursor = &after_open[close_idx + THINK_CLOSE_TAG.len()..];
            } else {
                if !after_open.is_empty() {
                    send_event_with_backpressure(
                        event_tx,
                        TokenEvent::reasoning(after_open),
                        cancel_token,
                        DEFAULT_CLIENT_SEND_TIMEOUT,
                    )?;
                }
                cursor = "";
            }
        }
        if let Some(close_idx) = cursor.find(THINK_CLOSE_TAG) {
            let reasoning = &cursor[..close_idx];
            if !reasoning.is_empty() {
                send_event_with_backpressure(
                    event_tx,
                    TokenEvent::reasoning(reasoning),
                    cancel_token,
                    DEFAULT_CLIENT_SEND_TIMEOUT,
                )?;
            }
            let after_close = &cursor[close_idx + THINK_CLOSE_TAG.len()..];
            if !after_close.is_empty() {
                send_event_with_backpressure(
                    event_tx,
                    TokenEvent::Delta {
                        text: after_close.to_owned(),
                        token: TokenId::new(token),
                        logprob: None,
                    },
                    cancel_token,
                    DEFAULT_CLIENT_SEND_TIMEOUT,
                )?;
            }
            return Ok(());
        }
        if !cursor.is_empty() {
            send_event_with_backpressure(
                event_tx,
                TokenEvent::Delta {
                    text: cursor.to_owned(),
                    token: TokenId::new(token),
                    logprob: None,
                },
                cancel_token,
                DEFAULT_CLIENT_SEND_TIMEOUT,
            )?;
        }
        return Ok(());
    }

    let delta_event = TokenEvent::Delta {
        text: token_str,
        token: TokenId::new(token),
        logprob: None,
    };

    send_event_with_backpressure(
        event_tx,
        delta_event,
        cancel_token,
        DEFAULT_CLIENT_SEND_TIMEOUT,
    )
}

pub(crate) fn execute_model_decode_step(
    engine: &Engine,
    lora_binding: &crate::lora::LoraTurnBinding,
    token: u32,
    session: &mut SessionState,
    logits: &mut [f32],
    event_tx: &mpsc::Sender<TokenEvent>,
) -> Result<(), FinishReason> {
    let admitted = engine.step_memory_pressure();
    tracing::trace!(
        admitted,
        "Reconciled engine memory pressure before decode step"
    );
    if let Err(err) = lora_binding.decode_step_with_lora(&engine.model, token, session, logits) {
        let is_lost =
            matches!(err, flm_common::Error::DeviceLost(_)) || engine.model.context.is_lost();
        let runtime_err = if is_lost {
            RuntimeError::DeviceLost(format!("Device lost during decode step: {err}"))
        } else {
            RuntimeError::Engine(format!("Decode step error: {err}"))
        };
        let sent = send_event_bounded(event_tx, TokenEvent::Failed(runtime_err), None);
        tracing::trace!(sent, "Emitted decode step error event");
        return Err(FinishReason::Error);
    }
    Ok(())
}

pub(crate) fn check_and_emit_stats(
    event_tx: &mpsc::Sender<TokenEvent>,
    stats: Option<&StatsCollector>,
    stats_interval: Option<Duration>,
    last_emit: &mut Instant,
) {
    let (Some(collector), Some(interval)) = (stats, stats_interval) else {
        return;
    };
    if last_emit.elapsed() >= interval {
        let frame = collector.snapshot();
        match event_tx.try_send(TokenEvent::Stats(frame)) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                tracing::trace!("Skipping telemetry stats frame due to full channel");
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                tracing::trace!("Client channel closed during stats emit");
            }
        }
        *last_emit = Instant::now();
    }
}

enum StepOutcome {
    Continue,
    Finish(FinishReason),
}

/// Sentinel value used to suppress EOS/stop logits on step 0 without triggering NaN/Inf traps.
pub const SUPPRESS_EOS_LOGIT: f32 = -1.0e30;

/// Typed error returned when first-step EOS suppression fails or is refused (`L80.D.8`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EosSuppressionError {
    /// Refused because all finite values in the logit buffer are equal.
    #[error("first-step EOS suppression refused: all finite logits are equal")]
    UniformFiniteLogits,
}

/// Suppress EOS and stop tokens on the first decode step (`L80.D.8`).
///
/// # Errors
/// Returns [`EosSuppressionError::UniformFiniteLogits`] if all finite logits are equal,
/// preventing emissions from degenerate or fast-argmax fallback buffers.
pub fn suppress_first_step_eos(
    logits: &mut [f32],
    engine: &Engine,
    eos_id: u32,
    stop_tokens: &[u32],
) -> Result<(), EosSuppressionError> {
    let mut first_alt: Option<f32> = None;
    let mut all_alt_equal = true;
    let mut has_alt = false;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let tok = match u32::try_from(idx) {
            Ok(t) => t,
            Err(err) => {
                tracing::debug!(idx, error = %err, "vocab index exceeds u32::MAX; skipping token");
                continue;
            }
        };
        let is_suppressed =
            tok == eos_id || stop_tokens.contains(&tok) || engine.tokenizer.is_eos(tok);
        if is_suppressed {
            continue;
        }
        has_alt = true;
        if let Some(first) = first_alt {
            if (val - first).abs() > f32::EPSILON {
                all_alt_equal = false;
                break;
            }
        } else {
            first_alt = Some(val);
        }
    }

    if !has_alt {
        return Ok(());
    }
    if first_alt.is_some() && all_alt_equal {
        return Err(EosSuppressionError::UniformFiniteLogits);
    }

    if let Some(slot) = usize::try_from(eos_id).map_or(None, |idx| logits.get_mut(idx)) {
        *slot = SUPPRESS_EOS_LOGIT;
    }
    for &eos_tok in engine.tokenizer.eos_token_ids() {
        if let Some(slot) = usize::try_from(eos_tok).map_or(None, |idx| logits.get_mut(idx)) {
            *slot = SUPPRESS_EOS_LOGIT;
        }
    }
    for &stop_tok in stop_tokens {
        if let Some(slot) = usize::try_from(stop_tok).map_or(None, |idx| logits.get_mut(idx)) {
            *slot = SUPPRESS_EOS_LOGIT;
        }
    }
    Ok(())
}

static DECODE_STEP_PANIC_FAULT_ONCE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Whether a decode step panic fault is armed, so every decode step can skip the mutex.
static DECODE_STEP_PANIC_FAULT_ARMED: AtomicBool = AtomicBool::new(false);

/// Arm (or clear when `message` is empty) a one-shot panic fault inside the next decode step (`L149.B.1`).
pub fn set_decode_step_panic_fault_once(message: impl Into<String>) {
    let msg = message.into();
    let mut guard = DECODE_STEP_PANIC_FAULT_ONCE.lock().unwrap_or_else(|poison| {
        tracing::warn!(
            error = %poison,
            "DECODE_STEP_PANIC_FAULT_ONCE mutex poisoned in set_decode_step_panic_fault_once; recovering"
        );
        poison.into_inner()
    });
    DECODE_STEP_PANIC_FAULT_ARMED.store(!msg.is_empty(), Ordering::Release);
    *guard = if msg.is_empty() { None } else { Some(msg) };
}

/// Take the armed one-shot decode step panic fault message, if any (`L149.B.1`).
#[must_use]
pub fn take_decode_step_panic_fault() -> Option<String> {
    if !DECODE_STEP_PANIC_FAULT_ARMED.load(Ordering::Acquire) {
        return None;
    }
    let mut guard = DECODE_STEP_PANIC_FAULT_ONCE.lock().unwrap_or_else(|poison| {
        tracing::warn!(
            error = %poison,
            "DECODE_STEP_PANIC_FAULT_ONCE mutex poisoned in take_decode_step_panic_fault; recovering"
        );
        poison.into_inner()
    });
    DECODE_STEP_PANIC_FAULT_ARMED.store(false, Ordering::Release);
    guard.take()
}

/// Extract a clean panic message string from a [`std::panic::catch_unwind`] payload (`L149.B.1`).
#[must_use]
pub fn extract_panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown runtime worker panic payload".to_owned()
    }
}

/// Per-slice sampling configuration shared by every step of a decode slice.
pub(crate) struct SliceSampling {
    /// Options for the first generated token (Trap T2 greedy when the architecture requires it).
    pub(crate) first: flm_engine::sampling::SamplingOptions,
    /// Options for every later token.
    pub(crate) steady: flm_engine::sampling::SamplingOptions,
    /// Optional schema constraint compiled from request JSON schema string (`L158.C.4`).
    pub(crate) schema_constraint: Option<flm_engine::SchemaConstraint>,
}

#[derive(Clone, Copy)]
struct SliceStepState<'a> {
    is_first: bool,
    eos_id: u32,
    sampling: &'a SliceSampling,
    lora_binding: &'a crate::lora::LoraTurnBinding,
}

/// Run first-step logits guards (when `is_first`), keep the turn from ending before it has any
/// visible content (first step, or right after a think block closed), and sample the next token.
///
/// Shared by the single-session decode loop and the concurrent multi-session batch so every
/// session follows the same per-token rules.
pub(crate) fn sample_step_token(
    args: &mut DecodeSliceArgs<'_>,
    is_first: bool,
    eos_id: u32,
    sampling: &SliceSampling,
    lora_binding: Option<&crate::lora::LoraTurnBinding>,
) -> Result<u32, FinishReason> {
    if is_first {
        let outcome = super::logits_guard::ensure_usable_first_step_logits(
            &super::logits_guard::FirstStepLogitsGuard {
                engine: args.engine,
                req: args.req,
                context_tokens: super::logits_guard::ContextTokenSource::SessionHistory,
                eos_id,
                stop_tokens: &args.req.stop_tokens,
                event_tx: args.event_tx,
                cancel_token: args.cancel_token,
                lora_binding,
            },
            args.session,
            args.logits,
        );
        if outcome == super::logits_guard::FirstStepLogits::Failed {
            return Err(FinishReason::Error);
        }
    }
    let suppress_eos = is_first || args.stream_decoder.needs_post_think_eos_suppression();
    if suppress_eos
        && let Err(err) =
            suppress_first_step_eos(args.logits, args.engine, eos_id, &args.req.stop_tokens)
        && is_first
    {
        let runtime_err = RuntimeError::Engine(err.to_string());
        let sent = send_event_bounded(
            args.event_tx,
            TokenEvent::Failed(runtime_err),
            Some(args.cancel_token),
        );
        tracing::trace!(sent, "Emitted EOS suppression error event");
        return Err(FinishReason::Error);
    }
    let step_options = if is_first {
        &sampling.first
    } else {
        &sampling.steady
    };
    let step_result = args.session.sample_token_step_with_workspace(
        args.logits,
        &args.session.token_history,
        step_options,
        sampling.schema_constraint.as_ref(),
        None,
    );
    step_result.map_err(|err| {
        let runtime_err = RuntimeError::Engine(format!("Sampling error: {err}"));
        if !send_event_bounded(
            args.event_tx,
            TokenEvent::Failed(runtime_err),
            Some(args.cancel_token),
        ) {
            tracing::error!("Failed to send sampling failure event within bounded timeout");
        }
        FinishReason::Error
    })
}

fn steady_step_requires_cpu_logits(
    sampling: &SliceSampling,
    stream_decoder: &DecodeStream,
) -> bool {
    sampling.schema_constraint.is_some()
        || stream_decoder.needs_post_think_eos_suppression()
        || flm_engine::sampling::InlineSamplingPlan::requires_host_logits(&sampling.steady)
}

fn execute_single_decode_step(
    args: &mut DecodeSliceArgs<'_>,
    step: SliceStepState<'_>,
    generated_count: &mut u32,
    tokens_in_slice: &mut usize,
) -> StepOutcome {
    if let Some(fault_message) = take_decode_step_panic_fault() {
        std::panic::resume_unwind(Box::new(fault_message));
    }
    // Tokens force-fed by the reasoning governor (think-close marker) bypass sampling.
    let forced = args.stream_decoder.next_forced_token();
    let token = match forced {
        Some(forced_token) => forced_token,
        None => match sample_step_token(
            args,
            step.is_first,
            step.eos_id,
            step.sampling,
            Some(step.lora_binding),
        ) {
            Ok(t) => t,
            Err(reason) => return StepOutcome::Finish(reason),
        },
    };
    *generated_count = generated_count.saturating_add(1);
    *tokens_in_slice = tokens_in_slice.saturating_add(1);

    if forced.is_none()
        && (token == step.eos_id
            || args.req.stop_tokens.contains(&token)
            || args.engine.tokenizer.is_eos(token))
    {
        return StepOutcome::Finish(FinishReason::Stop);
    }

    if let Err(reason) = emit_decoded_step_token(args, token, forced.is_some()) {
        return StepOutcome::Finish(reason);
    }

    if args.cancel_token.load(Ordering::Relaxed) {
        return StepOutcome::Finish(FinishReason::Cancelled);
    }

    // Configure host-logits requirement for the NEXT step BEFORE running the decode forward pass
    // so step 0 finishing does not trigger a wasted full-vocab GPU->CPU readback for step 1.
    let steady_requires_cpu = steady_step_requires_cpu_logits(step.sampling, args.stream_decoder);
    args.session.set_cpu_logits_required(steady_requires_cpu);

    if (*generated_count as usize) < args.max_tokens
        && let Err(reason) = execute_model_decode_step(
            args.engine,
            step.lora_binding,
            token,
            args.session,
            args.logits,
            args.event_tx,
        )
    {
        return StepOutcome::Finish(reason);
    }

    StepOutcome::Continue
}

fn resolve_slice_lora_binding(
    args: &DecodeSliceArgs<'_>,
) -> Result<crate::lora::LoraTurnBinding, FinishReason> {
    let Some(manager) = args.lora_manager else {
        if args
            .req
            .lora_adapters
            .as_deref()
            .is_some_and(|list| !list.is_empty())
        {
            emit_failed_error(
                args.event_tx,
                RuntimeError::InvalidRequest(
                    "Request specifies LoRA adapters but no AdapterHotSwapManager is attached"
                        .to_owned(),
                ),
            );
            return Err(FinishReason::Error);
        }
        return Ok(crate::lora::LoraTurnBinding::empty());
    };
    manager
        .bind_for_request(&args.engine.model, args.req.lora_adapters.as_deref())
        .map_err(|err| {
            let sent = send_event_bounded(
                args.event_tx,
                TokenEvent::Failed(RuntimeError::InvalidRequest(err.to_string())),
                Some(args.cancel_token),
            );
            tracing::trace!(sent, "Emitted LoRA binding failure event");
            FinishReason::Error
        })
}

pub(crate) fn run_decode_slice(
    args: &mut DecodeSliceArgs<'_>,
    generated_count: &mut u32,
    telemetry: DecodeTelemetry<'_>,
) -> (FinishReason, bool) {
    let eos_id = match resolve_request_eos(args.engine, args.event_tx) {
        Ok(id) => id,
        Err(reason) => return (reason, false),
    };
    let lora_binding = match resolve_slice_lora_binding(args) {
        Ok(binding) => binding,
        Err(reason) => return (reason, false),
    };
    let mut is_first = *generated_count == 0;
    if is_first || args.stream_decoder.needs_post_think_eos_suppression() {
        args.session.set_cpu_logits_required(true);
    }
    let mut tokens_in_slice: usize = 0;
    let request_options = request_sampling_options(args.req).with_resolved_seed();
    let first_token_greedy = args.engine.first_token_greedy();
    let schema_constraint = match args.req.grammar_schema.as_deref() {
        Some(s) => {
            match flm_engine::SchemaConstraint::from_str(s, args.engine.tokenizer.as_ref()) {
                Ok(c) => Some(c),
                Err(err) => {
                    let err_msg = format!("Failed to compile request grammar schema: {err}");
                    tracing::error!(error = %err, schema = %s, "Failed to compile request grammar schema; failing loudly");
                    let runtime_err = RuntimeError::InvalidRequest(err_msg);
                    if !send_event_bounded(
                        args.event_tx,
                        TokenEvent::Failed(runtime_err),
                        Some(args.cancel_token),
                    ) {
                        tracing::error!("Failed to send schema compilation failure event");
                    }
                    return (FinishReason::Error, false);
                }
            }
        }
        None => None,
    };
    let sampling = SliceSampling {
        first: request_options.for_step(true, first_token_greedy),
        steady: request_options.for_step(false, first_token_greedy),
        schema_constraint,
    };
    if sampling.schema_constraint.is_some() {
        args.session.set_cpu_logits_required(true);
    }
    if let Err(err) = args.engine.poll_pressure_fast_path() {
        tracing::debug!(error = %err, "EnginePressureFastPath poll warning on decode slice");
    }
    args.session.set_sampling_options(sampling.steady);
    let stats_interval = if telemetry.stats_hz > 0 && telemetry.stats.is_some() {
        Some(Duration::from_secs_f64(1.0 / f64::from(telemetry.stats_hz)))
    } else {
        None
    };
    let mut last_stats_emit = match stats_interval {
        Some(interval) if *generated_count == 0 => Instant::now()
            .checked_sub(interval)
            .unwrap_or_else(Instant::now),
        _ => Instant::now(),
    };

    while (*generated_count as usize) < args.max_tokens && tokens_in_slice < args.slice_tokens {
        if args.cancel_token.load(Ordering::Relaxed) {
            return (FinishReason::Cancelled, false);
        }

        let step_requires_cpu =
            is_first || steady_step_requires_cpu_logits(&sampling, args.stream_decoder);
        args.session.set_cpu_logits_required(step_requires_cpu);

        let step_start = telemetry.stats.map(|_collector| Instant::now());
        let outcome = execute_single_decode_step(
            args,
            SliceStepState {
                is_first,
                eos_id,
                sampling: &sampling,
                lora_binding: &lora_binding,
            },
            generated_count,
            &mut tokens_in_slice,
        );
        match outcome {
            StepOutcome::Continue => {}
            StepOutcome::Finish(reason) => return (reason, false),
        }
        is_first = false;

        if let (Some(collector), Some(start)) = (telemetry.stats, step_start) {
            collector.record_decode_step(start.elapsed(), 1);
        }

        check_and_emit_stats(
            args.event_tx,
            telemetry.stats,
            stats_interval,
            &mut last_stats_emit,
        );
    }

    if (*generated_count as usize) >= args.max_tokens {
        (FinishReason::Length, false)
    } else {
        (FinishReason::Length, true)
    }
}

/// Run the decode loop with telemetry instrumentation and optional `LoRA` manager binding.
pub(crate) fn run_decode_loop_with_lora(
    engine: &Engine,
    lora_manager: Option<&crate::lora::AdapterHotSwapManager>,
    req: &GenerateRequest,
    session: &mut SessionState,
    logits: &mut [f32],
    (event_tx, cancel_token): (&mpsc::Sender<TokenEvent>, &Arc<AtomicBool>),
    telemetry: DecodeTelemetry<'_>,
) -> (FinishReason, u32) {
    let max_gen = req.max_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let mut generated_count: u32 = 0;
    let mut stream_decoder = DecodeStream::new();
    let (finish_reason, _) = run_decode_slice(
        &mut DecodeSliceArgs {
            engine,
            req,
            session,
            logits,
            event_tx,
            cancel_token,
            slice_tokens: usize::MAX,
            max_tokens: max_gen,
            stream_decoder: &mut stream_decoder,
            lora_manager,
        },
        &mut generated_count,
        telemetry,
    );
    emit_decoder_tail(engine, stream_decoder.finish(), event_tx, cancel_token);
    (finish_reason, generated_count)
}

/// Run the decode loop with optional telemetry instrumentation.
pub fn run_decode_loop_instrumented(
    engine: &Engine,
    req: &GenerateRequest,
    session: &mut SessionState,
    logits: &mut [f32],
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
    telemetry: DecodeTelemetry<'_>,
) -> (FinishReason, u32) {
    run_decode_loop_with_lora(
        engine,
        None,
        req,
        session,
        logits,
        (event_tx, cancel_token),
        telemetry,
    )
}

/// Run the synchronous decode loop backwards-compatible interface.
pub fn run_decode_loop(
    engine: &Engine,
    req: &GenerateRequest,
    session: &mut SessionState,
    logits: &mut [f32],
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
) -> (FinishReason, u32) {
    run_decode_loop_instrumented(
        engine,
        req,
        session,
        logits,
        event_tx,
        cancel_token,
        DecodeTelemetry::disabled(),
    )
}

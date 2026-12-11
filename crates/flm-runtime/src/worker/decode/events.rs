//! Bounded event emission and `LoRA`-aware slice prefill helpers for the worker decode loop.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use flm_engine::{Engine, SessionState};
use tokio::sync::mpsc;

use crate::{
    error::RuntimeError,
    types::{FinishReason, TokenEvent, Usage},
};

const TERMINAL_EVENT_SEND_TIMEOUT: Duration = Duration::from_millis(50);
const CHANNEL_POLL_SLEEP: Duration = Duration::from_micros(100);

#[derive(Clone, Copy)]
pub(crate) struct LoraSlicePrefill<'a> {
    pub(crate) binding: &'a crate::lora::LoraTurnBinding,
    pub(crate) full_prompt_tokens: &'a [u32],
    pub(crate) slice_start_pos: usize,
    pub(crate) tokens: &'a [u32],
}

pub(crate) fn prefill_prompt_slice(
    engine: &Engine,
    tokens: &[u32],
    session: &mut SessionState,
    logits: &mut [f32],
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
) -> bool {
    let empty_binding = crate::lora::LoraTurnBinding::empty();
    let mut scratch = crate::lora::LoraEvalScratch::new();
    prefill_prompt_slice_with_lora(
        engine,
        LoraSlicePrefill {
            binding: &empty_binding,
            full_prompt_tokens: tokens,
            slice_start_pos: 0,
            tokens,
        },
        session,
        logits,
        &mut scratch,
        event_tx,
        cancel_token,
    )
}

pub(crate) fn prefill_prompt_slice_with_lora(
    engine: &Engine,
    slice: LoraSlicePrefill<'_>,
    session: &mut SessionState,
    logits: &mut [f32],
    lora_scratch: &mut crate::lora::LoraEvalScratch,
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
) -> bool {
    if slice.tokens.is_empty() {
        return true;
    }

    let chunk_size = engine.prefill_chunk_size;
    let chunk_len = chunk_size.get();
    let total_chunks = slice.tokens.chunks(chunk_len).len();
    let mut rel_offset = 0_usize;
    for (chunk_idx, chunk) in slice.tokens.chunks(chunk_len).enumerate() {
        if cancel_token.load(Ordering::Relaxed) {
            return false;
        }
        let is_final_chunk = chunk_idx + 1 == total_chunks;
        session.set_cpu_logits_required(is_final_chunk);
        let chunk_start_pos = slice.slice_start_pos.saturating_add(rel_offset);
        rel_offset = rel_offset.saturating_add(chunk.len());
        let prefill_res = slice
            .binding
            .prefill_chunk_with_lora(
                &engine.model,
                crate::lora::LoraPrefillChunk {
                    full_prompt_tokens: slice.full_prompt_tokens,
                    chunk_start_pos,
                    chunk,
                    chunk_size,
                    out_logits: if is_final_chunk {
                        Some(&mut *logits)
                    } else {
                        None
                    },
                },
                session,
            )
            .and_then(|()| {
                if !is_final_chunk {
                    return Ok(());
                }
                let chunk_end_pos = rel_offset
                    .saturating_add(slice.slice_start_pos)
                    .min(slice.full_prompt_tokens.len());
                let context_through_chunk = match slice.full_prompt_tokens.get(..chunk_end_pos) {
                    Some(prefix) => prefix,
                    None => slice.full_prompt_tokens,
                };
                let step_model = slice
                    .binding
                    .model_for_context(&engine.model, context_through_chunk)?;
                slice.binding.apply_lm_head_for_context(
                    &step_model,
                    session,
                    logits,
                    context_through_chunk,
                    lora_scratch,
                )
            });
        if let Err(err) = prefill_res {
            let is_lost =
                matches!(err, flm_common::Error::DeviceLost(_)) || engine.model.context.is_lost();
            let runtime_err = if is_lost {
                RuntimeError::DeviceLost(format!("Device lost during prefill: {err}"))
            } else {
                RuntimeError::Engine(format!("Prefill error: {err}"))
            };
            if !send_event_bounded(
                event_tx,
                TokenEvent::Failed(runtime_err),
                Some(cancel_token),
            ) {
                tracing::trace!("Client receiver dropped or timed out on prefill fail");
            }
            return false;
        }
    }
    true
}

pub(crate) fn send_event_bounded(
    event_tx: &mpsc::Sender<TokenEvent>,
    event: TokenEvent,
    cancel_token: Option<&AtomicBool>,
) -> bool {
    let mut cur_event = match event_tx.try_send(event) {
        Ok(()) => return true,
        Err(mpsc::error::TrySendError::Closed(_)) => return false,
        Err(mpsc::error::TrySendError::Full(unsent)) => unsent,
    };
    if cancel_token.is_some_and(|c| c.load(Ordering::Acquire)) {
        return false;
    }
    let start = Instant::now();
    loop {
        if cancel_token.is_some_and(|c| c.load(Ordering::Acquire)) {
            return false;
        }
        match event_tx.try_send(cur_event) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(unsent)) => {
                cur_event = unsent;
                if start.elapsed() >= TERMINAL_EVENT_SEND_TIMEOUT {
                    tracing::debug!(
                        "Client channel full on terminal event; dropping after bounded wait"
                    );
                    return false;
                }
                std::thread::yield_now();
                std::thread::sleep(CHANNEL_POLL_SLEEP);
            }
        }
    }
}

pub(crate) fn emit_done_event(
    event_tx: &mpsc::Sender<TokenEvent>,
    finish_reason: FinishReason,
    prompt_tokens_len: usize,
    generated_count: u32,
    reused_tokens: usize,
) {
    crate::checkpoint::flush_pending_pregen_anchor_persist();
    crate::worker::breakdown::log_streamed_weight_io(
        "decode",
        match usize::try_from(generated_count).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        None,
    );
    let prompt_count = match u32::try_from(prompt_tokens_len) {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(error = %err, prompt_tokens_len, "Prompt token length exceeded u32, clamping");
            u32::MAX
        }
    };
    let cached_count = if reused_tokens > 0 {
        match u32::try_from(reused_tokens) {
            Ok(c) => Some(c),
            Err(err) => {
                tracing::warn!(error = %err, reused_tokens, "Reused token count exceeded u32, clamping");
                Some(u32::MAX)
            }
        }
    } else {
        None
    };
    let usage = Usage {
        prompt_tokens: prompt_count,
        completion_tokens: generated_count,
        total_tokens: prompt_count.saturating_add(generated_count),
        cached_tokens: cached_count,
    };

    let done_ev = TokenEvent::Done {
        reason: finish_reason,
        usage,
    };
    if finish_reason == FinishReason::Cancelled {
        if let Err(send_err) = event_tx.try_send(done_ev) {
            tracing::trace!(error = %send_err, "Client channel full or dropped on cancelled Done event");
        }
    } else if !send_event_bounded(event_tx, done_ev, None) {
        tracing::trace!("Client receiver dropped or full on Done event");
    }
}

pub(crate) fn emit_cancelled_done(event_tx: &mpsc::Sender<TokenEvent>) {
    crate::checkpoint::flush_pending_pregen_anchor_persist();
    match event_tx.try_send(TokenEvent::Done {
        reason: FinishReason::Cancelled,
        usage: Usage::default(),
    }) {
        Ok(()) => {}
        Err(err) => {
            tracing::trace!(error = %err, "Client channel full or dropped on cancelled done");
        }
    }
}

pub(crate) fn emit_failed_error(event_tx: &mpsc::Sender<TokenEvent>, err: RuntimeError) {
    crate::checkpoint::flush_pending_pregen_anchor_persist();
    if !send_event_bounded(event_tx, TokenEvent::Failed(err), None) {
        tracing::trace!("Client receiver dropped or full on failed error");
    }
}

pub(crate) fn emit_worker_panic_error(event_tx: &mpsc::Sender<TokenEvent>, message: String) {
    let err = RuntimeError::WorkerPanicked { message };
    if let Some(panic_msg) = err.worker_panic_message() {
        tracing::error!(panic = %panic_msg, "Emitting WorkerPanicked error event to turn stream");
    }
    emit_failed_error(event_tx, err);
}

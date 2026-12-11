//! `flm_agent::InferenceBackend` and `flm_agent::GenerationHandle` bridge for [`crate::backend::LocalBackend`].

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flm_agent::TokenCount;
use flm_common::TokenId;
use tokio::sync::Mutex;

use super::{LOCAL_BACKEND_RUNTIMES, LocalBackend, record_ttft_breakdown_for_session};
use crate::{
    handle::GenerationHandle,
    types::{SessionId, TokenEvent},
};

#[derive(Debug)]
struct AgentGenerationHandle {
    handle: Mutex<GenerationHandle>,
    cancel_token: Arc<AtomicBool>,
    was_queued: AtomicBool,
    last_token_id: std::sync::atomic::AtomicU32,
    has_last_token_id: AtomicBool,
    last_ttft_breakdown: Arc<std::sync::Mutex<Option<crate::types::TtftBreakdown>>>,
    /// Session of the request, under which its TTFT breakdown is recorded.
    session_id: Option<String>,
    /// Prompt tokens the prefix cache restored, reported by `PrefillStarted`.
    prefill_cached_tokens: u32,
    /// Event held back while a queued request first reports leaving the queue.
    pending_event: Option<flm_agent::TokenEvent>,
}

impl AgentGenerationHandle {
    fn new(
        handle: GenerationHandle,
        last_ttft_breakdown: Arc<std::sync::Mutex<Option<crate::types::TtftBreakdown>>>,
        session_id: Option<String>,
    ) -> Self {
        let cancel_token = Arc::clone(handle.cancel_token());
        Self {
            handle: Mutex::new(handle),
            cancel_token,
            was_queued: AtomicBool::new(false),
            last_token_id: std::sync::atomic::AtomicU32::new(0),
            has_last_token_id: AtomicBool::new(false),
            last_ttft_breakdown,
            session_id,
            prefill_cached_tokens: 0,
            pending_event: None,
        }
    }

    /// Typed prefill progress. A request that waited in the queue first reports leaving it
    /// (`Queued` at position 0) and the progress follows on the next poll.
    fn prefill_event(
        was_queued: &AtomicBool,
        pending_event: &mut Option<flm_agent::TokenEvent>,
        cached_tokens: u32,
        processed_tokens: u32,
        total_tokens: u32,
    ) -> flm_agent::TokenEvent {
        let prefill = flm_agent::TokenEvent::Prefill {
            cached_tokens: cached_tokens.min(total_tokens),
            processed_tokens,
            total_tokens,
        };
        if was_queued.swap(false, Ordering::AcqRel) {
            *pending_event = Some(prefill);
            flm_agent::TokenEvent::Queued {
                queue_position: 0,
                estimated_wait_ms: None,
            }
        } else {
            prefill
        }
    }
}

impl flm_agent::GenerationHandle for AgentGenerationHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move {
            if let Some(pending) = self.pending_event.take() {
                return Some(pending);
            }
            let mut guard = self.handle.lock().await;
            while let Some(event) = guard.recv().await {
                match event {
                    TokenEvent::Delta {
                        text,
                        token,
                        logprob,
                    } => {
                        tracing::trace!(?token, ?logprob, "Mapping Delta to Content event");
                        self.last_token_id.store(token.get(), Ordering::Release);
                        self.has_last_token_id.store(true, Ordering::Release);
                        return Some(flm_agent::TokenEvent::content_with_token_id(
                            text,
                            Some(token.get()),
                        ));
                    }
                    TokenEvent::Token(text) => {
                        self.has_last_token_id.store(false, Ordering::Release);
                        return Some(flm_agent::TokenEvent::content_with_token_id(text, None));
                    }
                    TokenEvent::Reasoning { text } => {
                        self.has_last_token_id.store(false, Ordering::Release);
                        return Some(flm_agent::TokenEvent::reasoning_with_token_id(text, None));
                    }
                    TokenEvent::Done { reason, usage } => {
                        tracing::trace!(?reason, ?usage, "Mapping Done to Finish event");
                        return Some(flm_agent::TokenEvent::Finish);
                    }
                    TokenEvent::Finished { reason, stats } => {
                        tracing::trace!(?reason, ?stats, "Mapping Finished to Finish event");
                        return Some(flm_agent::TokenEvent::Finish);
                    }
                    TokenEvent::Failed(err) => {
                        return Some(flm_agent::TokenEvent::Error(err.to_string()));
                    }
                    TokenEvent::Accepted {
                        queue_pos,
                        estimated_wait_ms,
                    }
                    | TokenEvent::QueuePositionUpdate {
                        queue_pos,
                        estimated_wait_ms,
                    } => {
                        if queue_pos > 0 {
                            self.was_queued.store(true, Ordering::Release);
                            return Some(flm_agent::TokenEvent::Queued {
                                queue_position: queue_pos,
                                estimated_wait_ms: Some(estimated_wait_ms),
                            });
                        } else if self.was_queued.swap(false, Ordering::AcqRel) {
                            return Some(flm_agent::TokenEvent::Queued {
                                queue_position: 0,
                                estimated_wait_ms: Some(0),
                            });
                        }
                    }
                    TokenEvent::Queued { queue_pos } => {
                        if queue_pos > 0 {
                            self.was_queued.store(true, Ordering::Release);
                            return Some(flm_agent::TokenEvent::Queued {
                                queue_position: queue_pos,
                                estimated_wait_ms: None,
                            });
                        } else if self.was_queued.swap(false, Ordering::AcqRel) {
                            return Some(flm_agent::TokenEvent::Queued {
                                queue_position: 0,
                                estimated_wait_ms: None,
                            });
                        }
                    }
                    TokenEvent::PrefillStarted {
                        total_tokens,
                        cached_tokens,
                    } => {
                        tracing::trace!(
                            total_tokens,
                            cached_tokens,
                            "PrefillStarted event received in agent stream"
                        );
                        self.prefill_cached_tokens = cached_tokens;
                        return Some(Self::prefill_event(
                            &self.was_queued,
                            &mut self.pending_event,
                            cached_tokens,
                            cached_tokens,
                            total_tokens,
                        ));
                    }
                    TokenEvent::PrefillProgress {
                        processed_tokens,
                        total_tokens,
                        ..
                    } => {
                        tracing::trace!(
                            processed_tokens,
                            total_tokens,
                            "PrefillProgress event received in agent stream"
                        );
                        return Some(Self::prefill_event(
                            &self.was_queued,
                            &mut self.pending_event,
                            self.prefill_cached_tokens,
                            processed_tokens,
                            total_tokens,
                        ));
                    }
                    TokenEvent::Prefilled {
                        prompt_tokens,
                        ttft,
                        ..
                    } => {
                        tracing::trace!(
                            ?prompt_tokens,
                            ?ttft,
                            "Prefilled event received in agent stream"
                        );
                        let count = prompt_tokens.get();
                        return Some(Self::prefill_event(
                            &self.was_queued,
                            &mut self.pending_event,
                            self.prefill_cached_tokens,
                            count,
                            count,
                        ));
                    }
                    TokenEvent::Yielded { expected_idle } => {
                        tracing::trace!(?expected_idle, "Ignoring Yielded event in agent stream");
                    }
                    TokenEvent::Stats(stats) => {
                        tracing::trace!(?stats, "Ignoring Stats event in agent stream");
                    }
                    TokenEvent::TtftBreakdown { breakdown } => {
                        tracing::debug!(?breakdown, "Captured TtftBreakdown event in agent stream");
                        match self.last_ttft_breakdown.lock() {
                            Ok(mut guard) => {
                                *guard = Some(breakdown.clone());
                            }
                            Err(poisoned) => {
                                *poisoned.into_inner() = Some(breakdown.clone());
                            }
                        }
                        if let Some(session_id) = &self.session_id {
                            record_ttft_breakdown_for_session(session_id, breakdown);
                        }
                    }
                }
            }
            None
        })
    }

    fn abort(&mut self) {
        self.cancel_token.store(true, Ordering::Release);
        match self.handle.try_lock() {
            Ok(mut guard) => {
                guard.abort();
            }
            Err(try_lock_err) => {
                tracing::debug!(
                    error = %try_lock_err,
                    "AgentGenerationHandle mutex held during abort; cancel_token set atomically"
                );
            }
        }
    }

    fn last_token_id(&self) -> Option<u32> {
        self.has_last_token_id
            .load(Ordering::Acquire)
            .then(|| self.last_token_id.load(Ordering::Acquire))
    }
}

impl flm_agent::InferenceBackend for LocalBackend {
    fn snapshot_anchor(
        &self,
        session_id: &flm_agent::types::SessionId,
    ) -> Option<flm_agent::backend::PrefixAnchor> {
        let sid = SessionId::new(session_id.as_str());
        self.runtime
            .snapshot_anchor(&sid)
            .map(|anc| flm_agent::backend::PrefixAnchor {
                session_id: session_id.clone(),
                length: anc.token_history.len(),
            })
    }
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.agent_caps
    }

    fn default_thinking_enabled(&self) -> bool {
        self.default_thinking_enabled
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        let addr = std::ptr::from_ref::<Self>(self) as usize;
        let mut guard = LOCAL_BACKEND_RUNTIMES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|_, weak| weak.strong_count() > 0);
        guard.insert(addr, Arc::downgrade(&self.runtime));
        drop(guard);
        Some(!self.runtime.engine().is_fully_resident())
    }

    fn preserves_historical_reasoning(&self) -> bool {
        self.preserves_historical_reasoning
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.parser_dialect
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        enable_thinking && self.prefills_open_think_when_enabled
    }

    fn model_id(&self) -> &str {
        Self::model_id(self)
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        match self.stats_collector().measured_prefill_and_decode_tok_s() {
            (Some(pp), Some(tg)) => Some((pp, tg)),
            _ => None,
        }
    }

    fn available_models(&self) -> Vec<serde_json::Value> {
        flm_agent::backend::build_available_model_card(Self::model_id(self), &self.agent_caps)
            .into_iter()
            .collect()
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, flm_agent::backend::AgentError> {
        const MIN_EMBED_ENERGY: f64 = 1e-12_f64;

        let tokens = Self::tokenize(self, text, false).map_err(|err| {
            flm_agent::backend::AgentError::Backend(format!(
                "LocalBackend::embed tokenization failed: {err}"
            ))
        })?;
        if tokens.is_empty() {
            return Err(flm_agent::backend::AgentError::Backend(
                "LocalBackend::embed cannot embed empty token sequence".to_owned(),
            ));
        }
        let model = &self.runtime.engine().model;
        let hidden_dim = model.word_embeddings.in_features;
        let vocab_size = model.word_embeddings.out_features;
        if hidden_dim == 0 || vocab_size == 0 {
            return Err(flm_agent::backend::AgentError::Backend(
                "LocalBackend::embed model word_embeddings dimensions are invalid (0)".to_owned(),
            ));
        }

        let mut row_buf = vec![0.0_f32; hidden_dim];
        let mut pooled = vec![0.0_f64; hidden_dim];
        let token_count_u32 = u32::try_from(tokens.len()).map_err(|err| {
            flm_agent::backend::AgentError::Backend(format!(
                "LocalBackend::embed token count overflowed u32: {err}"
            ))
        })?;
        let inv_len = 1.0_f64 / f64::from(token_count_u32);

        let embed_scale = model
            .gemma4_ext
            .as_deref()
            .map_or(1.0_f32, |ext| ext.embed_scale)
            * model.embedding_multiplier().unwrap_or(1.0_f32);
        let apply_embed_scale = (embed_scale - 1.0_f32).abs() > f32::EPSILON;

        for tok in tokens {
            let row = (tok.get() as usize) % vocab_size;
            model.word_embeddings.dequant_row(row, &mut row_buf);
            if apply_embed_scale {
                for val in &mut row_buf {
                    *val *= embed_scale;
                }
            }
            if model.norm.dim == hidden_dim {
                model.norm.forward_inplace(&mut row_buf);
            }
            for (dst, &src) in pooled.iter_mut().zip(row_buf.iter()) {
                *dst += f64::from(src) * inv_len;
            }
        }

        let norm_sq: f64 = pooled.iter().map(|&x| x * x).sum();
        if !norm_sq.is_finite() || norm_sq <= MIN_EMBED_ENERGY {
            return Err(flm_agent::backend::AgentError::Backend(
                "LocalBackend::embed produced zero-energy embedding".to_owned(),
            ));
        }
        let inv_norm = 1.0_f64 / norm_sq.sqrt();
        for val in &mut pooled {
            *val *= inv_norm;
        }
        Ok(pooled)
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        match Self::count_tokens(self, text) {
            Ok(count) => Some(count),
            Err(err) => {
                tracing::debug!(error = %err, "LocalBackend::count_tokens failed; falling back to None");
                None
            }
        }
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        match Self::tokenize(self, text, false) {
            Ok(tokens) => tokens.into_iter().map(TokenId::get).collect(),
            Err(err) => {
                tracing::debug!(error = %err, "LocalBackend::tokenize failed; falling back to backend text tokenizer");
                let vocab_modulus = self.agent_caps.max_context_length.get().max(65_536);
                flm_agent::backend::tokenize_backend_text(text, vocab_modulus)
            }
        }
    }

    fn generate(&self, req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        Box::pin(async move {
            let session_id = req.session_id.as_ref().map(|id| id.as_str().to_owned());
            let gen_req = self.translate_agent_generate_request(req);
            let handle = self.submit(gen_req).map_err(|e| e.to_string())?;
            let agent_handle: Box<dyn flm_agent::GenerationHandle> =
                Box::new(AgentGenerationHandle::new(
                    handle,
                    Arc::clone(&self.last_ttft_breakdown),
                    session_id,
                ));
            Ok(agent_handle)
        })
    }

    fn create_yield_handler(
        &self,
        session_id: &flm_agent::SessionId,
    ) -> Option<Arc<dyn flm_agent::YieldHandler>> {
        Some(self.create_yield_handler(SessionId::new(session_id.as_str())))
    }
}

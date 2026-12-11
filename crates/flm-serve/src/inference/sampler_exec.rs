//! Direct engine sampler-chain execution and session/admission helpers for [`RuntimeBackend`] (`L140.C.4`).
//!
//! Threads canonical [`flm_common::sampling::SamplingParams`] from all HTTP surfaces (`/completion`,
//! `/v1/completions`, `/v1/chat/completions`, `/api/generate`, `/api/chat`) into the engine's
//! [`flm_engine::SamplingWorkspace`] / [`flm_engine::LogitSamplerPipeline`].

#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_runtime::{
    AdapterIdentity,
    lora::{
        AdapterHotSwapManager, RequestLoraAdapter, can_coalesce_adapter_sets,
        partition_into_isolated_adapter_batches,
    },
};

use crate::{
    backend::InferenceBackend,
    inference::{
        backend::RuntimeBackend,
        lora_cache::{AdapterCacheKey, ScopedSessionState},
    },
};

/// Returns `true` when every media slot in `plan` has resolvable payload bytes and is supported by
/// an attached vision/audio projector on `model` so HTTP requests execute real multimodal prefill.
pub(crate) fn prompt_plan_media_supported_by_model(
    model: &flm_model::Model,
    plan: &flm_tokenizer::PromptPlan,
) -> bool {
    if !plan.has_media() {
        return false;
    }
    plan.media().iter().all(|slot| {
        let supported = match slot.kind {
            flm_tokenizer::MediaKind::Audio => model.has_audio(),
            flm_tokenizer::MediaKind::Image | flm_tokenizer::MediaKind::Video => model.has_vision(),
        };
        supported && slot.resolve_payload_bytes().is_some()
    })
}

/// Active per-request `LoRA` / `aLoRA` execution context (`L145.D.2`).
#[derive(Debug, Clone)]
pub struct ActiveLoraContext {
    /// Shared [`AdapterHotSwapManager`] from [`crate::state::AppState`].
    pub manager: Arc<AdapterHotSwapManager>,
    /// Optional per-request `lora: [{ id, scale }]` override list.
    pub request_lora: Option<Vec<RequestLoraAdapter>>,
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_SAMPLING_PARAMS: RefCell<Option<flm_common::sampling::SamplingParams>> =
        const { RefCell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_SCHEMA_CONSTRAINT: RefCell<Option<flm_engine::SchemaConstraint>> =
        const { RefCell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_LORA_CONTEXT: RefCell<Option<ActiveLoraContext>> =
        const { RefCell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_TENANT_SCOPE: RefCell<Option<String>> =
        const { RefCell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static CURRENT_TURN_SAMPLE_OUTPUTS: RefCell<Option<Vec<flm_common::sampling::SampleOutput>>> =
        const { RefCell::new(None) };
    static CURRENT_TURN_PREFILLED_TOKENS: RefCell<Option<usize>> = const { RefCell::new(None) };
}

static NEXT_DECODE_WAVE_SEQ: AtomicU64 = AtomicU64::new(1);

fn pending_adapter_wave() -> &'static Mutex<Vec<(u64, AdapterIdentity)>> {
    static PENDING: OnceLock<Mutex<Vec<(u64, AdapterIdentity)>>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(Vec::new()))
}

fn recorded_decode_batches_store() -> &'static Mutex<Vec<Vec<AdapterIdentity>>> {
    static STORE: OnceLock<Mutex<Vec<Vec<AdapterIdentity>>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Enqueue a request's active [`AdapterIdentity`] into the pending decode batch wave (`L145.D.2`).
pub fn enqueue_request_into_decode_wave(identity: AdapterIdentity) {
    let seq = NEXT_DECODE_WAVE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut guard = pending_adapter_wave().lock().unwrap_or_else(|poisoned| {
        tracing::warn!(error = %poisoned, "pending_adapter_wave mutex poisoned; recovering");
        poisoned.into_inner()
    });
    guard.push((seq, identity));
}

/// Partition all concurrently pending decode requests into adapter-homogeneous decode batches.
///
/// Uses [`partition_into_isolated_adapter_batches`] so requests with different active adapter sets
/// are never coalesced into the same decode batch (`L145.D.2`).
#[must_use]
pub fn flush_pending_adapter_decode_wave() -> Vec<Vec<AdapterIdentity>> {
    let wave = {
        let mut guard = pending_adapter_wave().lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "pending_adapter_wave mutex poisoned; recovering");
            poisoned.into_inner()
        });
        std::mem::take(&mut *guard)
    };
    if wave.is_empty() {
        return Vec::new();
    }
    let wave_identities: Vec<AdapterIdentity> = wave.iter().map(|(_seq, id)| *id).collect();
    let partitioned =
        partition_into_isolated_adapter_batches(&wave_identities, wave_identities.len(), false);
    let mut batches = Vec::with_capacity(partitioned.len());
    for group in partitioned {
        let identities: Vec<AdapterIdentity> = group
            .into_iter()
            .filter_map(|idx| wave_identities.get(idx).copied())
            .collect();
        debug_assert!(
            identities
                .windows(2)
                .all(|pair| matches!(pair, [a, b] if can_coalesce_adapter_sets(a, b, false)))
        );
        flm_runtime::worker::record_decode_batch_size(identities.len());
        batches.push(identities);
    }
    let mut store = recorded_decode_batches_store()
        .lock()
        .unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "recorded_decode_batches_store mutex poisoned; recovering");
            poisoned.into_inner()
        });
    store.extend(batches.iter().cloned());
    batches
}

/// Return all recorded decode batches (each batch is a `Vec<AdapterIdentity>` of coalesced requests) (`L145.D.2`).
#[must_use]
pub fn recorded_decode_batches() -> Vec<Vec<AdapterIdentity>> {
    let guard = recorded_decode_batches_store()
        .lock()
        .unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "recorded_decode_batches_store mutex poisoned; recovering");
            poisoned.into_inner()
        });
    guard.clone()
}

/// Clear the recorded decode batch log (`L145.D.2`).
pub fn clear_recorded_decode_batches() {
    {
        let mut pending = pending_adapter_wave().lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "pending_adapter_wave mutex poisoned; recovering");
            poisoned.into_inner()
        });
        pending.clear();
    }
    let mut store = recorded_decode_batches_store()
        .lock()
        .unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "recorded_decode_batches_store mutex poisoned; recovering");
            poisoned.into_inner()
        });
    store.clear();
}

/// Execute `f` with `manager` and optional per-request `request_lora` overrides installed as the
/// active thread-local [`ActiveLoraContext`] (`L145.D.2`).
pub fn with_active_lora_context<R>(
    manager: &Arc<AdapterHotSwapManager>,
    request_lora: Option<&[RequestLoraAdapter]>,
    f: impl FnOnce() -> R,
) -> R {
    struct LoraContextGuard {
        prev: Option<ActiveLoraContext>,
    }
    impl Drop for LoraContextGuard {
        fn drop(&mut self) {
            let prev = self.prev.take();
            ACTIVE_LORA_CONTEXT.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let ctx = ActiveLoraContext {
        manager: Arc::clone(manager),
        request_lora: request_lora.map(<[RequestLoraAdapter]>::to_vec),
    };
    let prev = ACTIVE_LORA_CONTEXT.with(|cell| cell.borrow_mut().replace(ctx));
    let _guard = LoraContextGuard { prev };
    f()
}

/// Return a clone of the currently active thread-local [`ActiveLoraContext`], if any (`L145.D.2`).
#[must_use]
pub fn active_lora_context() -> Option<ActiveLoraContext> {
    ACTIVE_LORA_CONTEXT.with(|cell| cell.borrow().clone())
}

/// Return `true` if the current thread has an active [`ActiveLoraContext`] with either per-request
/// `lora` overrides or at least one loaded adapter in its [`AdapterHotSwapManager`] (`L145.D.2`).
#[must_use]
pub fn has_active_lora_for_request() -> bool {
    ACTIVE_LORA_CONTEXT.with(|cell| {
        cell.borrow().as_ref().is_some_and(|ctx| {
            ctx.request_lora.is_some() || !ctx.manager.list_adapters().is_empty()
        })
    })
}

/// RAII guard restoring the previous thread-local [`flm_common::sampling::SamplingParams`] on drop.
#[derive(Debug)]
pub struct ActiveSamplingParamsGuard {
    prev: Option<flm_common::sampling::SamplingParams>,
}

impl Drop for ActiveSamplingParamsGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_SAMPLING_PARAMS.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Execute `f` with `params` installed as the active thread-local [`flm_common::sampling::SamplingParams`] (`L140.C.4`).
pub fn with_active_sampling_params<R>(
    params: &flm_common::sampling::SamplingParams,
    f: impl FnOnce() -> R,
) -> R {
    let prev = ACTIVE_SAMPLING_PARAMS.with(|cell| cell.borrow_mut().replace(params.clone()));
    let _guard = ActiveSamplingParamsGuard { prev };
    f()
}

/// Return a clone of the currently active thread-local [`flm_common::sampling::SamplingParams`], if any.
#[must_use]
pub fn active_sampling_params() -> Option<flm_common::sampling::SamplingParams> {
    ACTIVE_SAMPLING_PARAMS.with(|cell| cell.borrow().clone())
}

/// Execute `f` with `constraint` installed as the active thread-local schema constraint (`L143.C.1`).
pub fn with_active_schema_constraint<R>(
    constraint: Option<&flm_engine::SchemaConstraint>,
    f: impl FnOnce() -> R,
) -> R {
    struct ConstraintGuard {
        prev: Option<flm_engine::SchemaConstraint>,
    }
    impl Drop for ConstraintGuard {
        fn drop(&mut self) {
            let prev = self.prev.take();
            ACTIVE_SCHEMA_CONSTRAINT.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let prev = ACTIVE_SCHEMA_CONSTRAINT
        .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), constraint.cloned()));
    let _guard = ConstraintGuard { prev };
    f()
}

/// Return a clone of the currently active thread-local schema constraint, if any (`L143.C.1`).
#[must_use]
pub fn active_schema_constraint() -> Option<flm_engine::SchemaConstraint> {
    ACTIVE_SCHEMA_CONSTRAINT.with(|cell| cell.borrow().clone())
}

/// Execute `f` with `tenant_scope` installed as the active thread-local tenant identifier (`B-09`).
pub fn with_active_tenant_scope<R>(tenant_scope: Option<&str>, f: impl FnOnce() -> R) -> R {
    struct TenantScopeGuard {
        prev: Option<String>,
    }
    impl Drop for TenantScopeGuard {
        fn drop(&mut self) {
            let prev = self.prev.take();
            ACTIVE_TENANT_SCOPE.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let next = tenant_scope.map(str::to_owned);
    let prev = ACTIVE_TENANT_SCOPE.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), next));
    let _guard = TenantScopeGuard { prev };
    f()
}

/// Return the currently active thread-local tenant identifier, if any (`B-09`).
#[must_use]
pub fn active_tenant_scope() -> Option<String> {
    ACTIVE_TENANT_SCOPE.with(|cell| cell.borrow().clone())
}

/// Clear and begin capturing per-request [`flm_common::sampling::SampleOutput`]s on the current worker thread (`B-09`).
pub fn clear_current_turn_sample_outputs() {
    CURRENT_TURN_SAMPLE_OUTPUTS.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Drain the per-request [`flm_common::sampling::SampleOutput`]s produced during the current worker turn (`B-09`).
#[must_use]
pub fn take_current_turn_sample_outputs() -> Option<Vec<flm_common::sampling::SampleOutput>> {
    CURRENT_TURN_SAMPLE_OUTPUTS.with(|cell| cell.borrow_mut().take())
}

/// Clear the recorded actual prefilled token count on the current worker thread (`L208.B`).
pub fn clear_current_turn_prefilled_tokens() {
    CURRENT_TURN_PREFILLED_TOKENS.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Record the actual prefilled token count (`session.step`, including dynamically expanded media rows)
/// on the current worker thread (`L208.B`).
pub fn record_current_turn_prefilled_tokens(tokens: usize) {
    CURRENT_TURN_PREFILLED_TOKENS.with(|cell| {
        *cell.borrow_mut() = Some(tokens);
    });
}

/// Take the actual prefilled token count recorded during the current worker turn (`L208.B`).
#[must_use]
pub fn take_current_turn_prefilled_tokens() -> Option<usize> {
    CURRENT_TURN_PREFILLED_TOKENS.with(|cell| cell.borrow_mut().take())
}

/// Result of running the engine sampler chain directly on [`RuntimeBackend`] (`L140.C.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSamplerRun {
    /// Sampled vocabulary token IDs in decode order.
    pub tokens: Vec<u32>,
    /// Concatenated decoded output text.
    pub text: String,
    /// Detailed per-step sampler outputs (`token_id`, `logprob`, `top_logprobs`, `executed_stages`).
    pub outputs: Vec<flm_common::sampling::SampleOutput>,
}

/// Check whether `params` requires direct [`flm_common::sampling::LogitSamplerPipeline`] execution.
///
/// Returns `true` when `params` activates any extended sampler stage, non-default penalty window,
/// or top-logprobs collection.
#[must_use]
pub fn requires_direct_sampler_chain(params: &flm_common::sampling::SamplingParams) -> bool {
    let engine_params = flm_engine::SamplingParams::from_core_params(params);
    engine_params.uses_extended_chain()
        || params
            .repetition_penalty
            .is_some_and(|p| (p - 1.0).abs() > f32::EPSILON)
        || params
            .frequency_penalty
            .is_some_and(|p| p.abs() > f32::EPSILON)
        || params
            .presence_penalty
            .is_some_and(|p| p.abs() > f32::EPSILON)
}

impl RuntimeBackend {
    /// Enable or disable unconditional direct [`flm_common::sampling::LogitSamplerPipeline`] execution on this backend (`L140.C.4`).
    #[must_use]
    pub const fn with_direct_sampler_chain(mut self, enabled: bool) -> Self {
        self.force_sampler_chain = enabled;
        self
    }

    /// Return the most recent [`flm_common::sampling::SamplingParams`] executed by this backend (`L140.C.4`).
    #[must_use]
    pub fn last_sampling_params(&self) -> Option<flm_common::sampling::SamplingParams> {
        let guard = self.last_sampling_params.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_sampling_params mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.clone()
    }

    /// Return the per-token [`flm_common::sampling::SampleOutput`]s from the most recent sampler-chain execution (`L140.C.4`).
    #[must_use]
    pub fn last_sample_outputs(&self) -> Vec<flm_common::sampling::SampleOutput> {
        let guard = self.last_sample_outputs.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_sample_outputs mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.clone()
    }

    /// Record `params` as the most recently received [`flm_common::sampling::SamplingParams`].
    pub(crate) fn record_sampling_params(&self, params: &flm_common::sampling::SamplingParams) {
        let mut guard = self.last_sampling_params.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_sampling_params mutex poisoned; recovering");
            poisoned.into_inner()
        });
        *guard = Some(params.clone());
    }

    /// Run the engine sampler chain directly for `prompt`, `max_tokens`, and `params`, returning
    /// the sampled token IDs, decoded text, and [`flm_common::sampling::SampleOutput`]s (`L140.C.4`).
    ///
    /// # Errors
    /// Returns an error string if no [`flm_runtime::Runtime`] is attached or if execution fails.
    pub fn run_engine_with_sampling_params(
        &self,
        prompt: &str,
        max_tokens: usize,
        params: &flm_common::sampling::SamplingParams,
    ) -> Result<EngineSamplerRun, String> {
        let mut tokens = Vec::new();
        let (text, outputs) = self.execute_sampled_completion_with_outputs(
            prompt,
            None,
            Some(max_tokens),
            params,
            &mut |_piece, tok| {
                tokens.push(tok);
                Ok(true)
            },
        )?;
        Ok(EngineSamplerRun {
            tokens,
            text,
            outputs,
        })
    }

    /// Execute sampled completion with logprobs using the attached [`flm_runtime::Runtime`] (`L140.C.4`, `L168.A.7`).
    ///
    /// # Errors
    /// Returns an error string if no [`flm_runtime::Runtime`] is attached or if prefill/decode fails.
    pub fn execute_sampled_completion_with_logprobs(
        &self,
        prompt: &str,
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        max_tokens: Option<usize>,
        params: &flm_common::sampling::SamplingParams,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let (text, _outputs) = self.execute_sampled_completion_with_outputs(
            prompt,
            prompt_plan,
            max_tokens,
            params,
            callback,
        )?;
        Ok(text)
    }

    /// Execute sampled completion scoped to an optional pinned `session_id` (`L179.A`).
    pub(crate) fn execute_sampled_completion_for_session(
        &self,
        prompt: &str,
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        session_id: Option<&str>,
        max_tokens: Option<usize>,
        params: &flm_common::sampling::SamplingParams,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let (text, _outputs) = self.execute_sampled_session_outputs(
            prompt,
            prompt_plan,
            session_id,
            max_tokens,
            params,
            callback,
        )?;
        Ok(text)
    }

    /// Execute sampled completion returning `(decoded_text, per_step_sample_outputs)` directly without
    /// racing on shared backend fields across concurrent tenants (`SEC-19`).
    ///
    /// # Errors
    /// Returns an error string if no [`flm_runtime::Runtime`] is attached or if prefill/decode fails.
    pub fn execute_sampled_completion_with_outputs(
        &self,
        prompt: &str,
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        max_tokens: Option<usize>,
        params: &flm_common::sampling::SamplingParams,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<(String, Vec<flm_common::sampling::SampleOutput>), String> {
        self.execute_sampled_session_outputs(
            prompt,
            prompt_plan,
            None,
            max_tokens,
            params,
            callback,
        )
    }

    fn execute_sampled_session_outputs(
        &self,
        prompt: &str,
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        session_id: Option<&str>,
        max_tokens: Option<usize>,
        params: &flm_common::sampling::SamplingParams,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<(String, Vec<flm_common::sampling::SampleOutput>), String> {
        let Some(ref rt) = self.runtime else {
            return Err(
                "RuntimeBackend::execute_sampled_completion_with_logprobs requires an attached Runtime"
                    .to_owned(),
            );
        };
        self.record_sampling_params(params);
        let wave_batches = flush_pending_adapter_decode_wave();
        if !wave_batches.is_empty() {
            tracing::debug!(
                flushed_count = wave_batches.len(),
                "flushed pending adapter decode wave"
            );
        }
        let plan_tokens = prompt_plan
            .filter(|plan| plan.has_media() || !self.force_sampler_chain)
            .map(flm_tokenizer::PromptPlan::flatten_tokens)
            .filter(|t| !t.is_empty());
        let prompt_tokens = match plan_tokens {
            Some(tokens) => tokens,
            None => self.encode(prompt, false)?,
        };
        let steps = max_tokens.unwrap_or(16).max(1);
        let engine = rt.engine();
        let lora_binding = match active_lora_context() {
            Some(ctx) => ctx
                .manager
                .bind_for_request(&engine.model, ctx.request_lora.as_deref())
                .map_err(|err| err.to_string())?,
            None => rt
                .lora_manager()
                .bind_for_request(&engine.model, None)
                .map_err(|err| err.to_string())?,
        };
        self.decode_sampler_steps(
            &engine,
            (&prompt_tokens, prompt_plan, session_id, steps),
            &lora_binding,
            params,
            callback,
        )
    }

    fn prefill_sampler_session(
        &self,
        engine: &flm_engine::Engine,
        prompt_tokens: &[u32],
        lora_binding: &flm_runtime::LoraTurnBinding,
        lora_scratch: &mut flm_runtime::LoraEvalScratch,
        session: &mut flm_engine::SessionState,
        logits: &mut [f32],
    ) -> Result<usize, String> {
        let min_toks = self.chunk_cache_min_tokens.load(Ordering::Acquire);
        let active_tenant = active_tenant_scope();
        let (base_tid, _) = Self::resolve_tenant_id(active_tenant.as_deref());
        let active_digest = lora_binding.adapter_identity(Some(prompt_tokens)).digest();
        let act_start = lora_binding.earliest_activation_pos(prompt_tokens);

        // Conditional aLoRA transitioning inside `prompt_tokens`: base prefix shares base ChunkCache,
        // post-invocation suffix evaluates strictly on the adapter-bound model.
        if let Some(split) = act_start
            && split > 0
            && split < prompt_tokens.len()
        {
            let pre = prompt_tokens.get(..split).unwrap_or(&[]);
            let post = prompt_tokens.get(split..).unwrap_or(&[]);
            let base_reused = if min_toks > 0 && !pre.is_empty() {
                let mut pre_logits = vec![0.0_f32; engine.model.config.vocab_size];
                self.chunk_caches
                    .lock()
                    .unwrap_or_else(|poisoned| {
                        tracing::warn!(error = %poisoned, "chunk_caches mutex poisoned; recovering");
                        poisoned.into_inner()
                    })
                    .entry(AdapterCacheKey::base(base_tid))
                    .or_insert_with(|| crate::inference::chunk_cache::ChunkCache::new(min_toks))
                    .prefill_with_chunk_cache(
                        &engine.model,
                        pre,
                        session,
                        Some(engine.prefill_chunk_size),
                        &mut pre_logits,
                        false,
                    )
                    .map_err(|err| err.to_string())?
            } else {
                flm_engine::prefill_intermediate_chunk(
                    &engine.model,
                    pre,
                    session,
                    Some(engine.prefill_chunk_size),
                )
                .map_err(|err| err.to_string())?;
                0
            };
            lora_binding
                .prefill_chunk_with_lora(
                    &engine.model,
                    flm_runtime::LoraPrefillChunk {
                        full_prompt_tokens: prompt_tokens,
                        chunk_start_pos: split,
                        chunk: post,
                        chunk_size: engine.prefill_chunk_size,
                        out_logits: Some(logits),
                    },
                    session,
                )
                .map_err(|err| err.to_string())?;
            let post_model = lora_binding
                .model_for_context(&engine.model, prompt_tokens)
                .map_err(|err| err.to_string())?;
            Self::ensure_cpu_bound_lm_head_projected(&post_model, session, logits);
            return Ok(base_reused);
        }

        let step_model = lora_binding
            .model_for_context(&engine.model, prompt_tokens)
            .map_err(|err| err.to_string())?;
        let cache_key = AdapterCacheKey::new(base_tid, active_digest);
        let reused = if min_toks > 0 {
            self.chunk_caches
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "chunk_caches mutex poisoned; recovering");
                    poisoned.into_inner()
                })
                .entry(cache_key)
                .or_insert_with(|| crate::inference::chunk_cache::ChunkCache::new(min_toks))
                .prefill_with_chunk_cache(
                    &step_model,
                    prompt_tokens,
                    session,
                    Some(engine.prefill_chunk_size),
                    logits,
                    false,
                )
                .map_err(|err| err.to_string())?
        } else {
            flm_engine::prefill(
                &step_model,
                prompt_tokens,
                session,
                Some(engine.prefill_chunk_size),
                logits,
            )
            .map_err(|err| err.to_string())?;
            0
        };
        lora_binding
            .apply_lm_head_for_context(&step_model, session, logits, prompt_tokens, lora_scratch)
            .map_err(|err| err.to_string())?;
        Self::ensure_cpu_bound_lm_head_projected(&step_model, session, logits);
        if reused > 0 {
            self.record_cached_prefix_tokens_for_digest(None, active_digest, reused);
        }
        Ok(reused)
    }

    fn ensure_cpu_bound_lm_head_projected(
        step_model: &flm_model::Model,
        session: &mut flm_engine::SessionState,
        logits: &mut [f32],
    ) {
        let hidden_size = step_model.config.hidden_size;
        if session.gpu_state.is_none() && step_model.lm_head_lora.is_some() {
            if session.model_state.final_normed.len() < hidden_size {
                session.model_state.final_normed.resize(hidden_size, 0.0);
            }
            let flm_model::ModelState {
                ref last_hidden,
                ref mut final_normed,
                ..
            } = session.model_state;
            if let Some(last_h) = last_hidden.get(..hidden_size)
                && let Some(norm_dst) = final_normed.get_mut(..hidden_size)
                && let Some(logits_slice) = logits.get_mut(..step_model.config.vocab_size)
            {
                step_model.norm.forward(last_h, norm_dst);
                step_model.project_final_head(norm_dst, logits_slice);
                flm_engine::sampling::invalidate_fast_gpu_argmax_for_ptr(
                    logits_slice.as_ptr() as usize
                );
            }
        }
    }

    fn prepare_sampler_session_state(
        &self,
        engine: &flm_engine::Engine,
        prompt_tokens: &[u32],
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        session_id: Option<&str>,
        lora_binding: &flm_runtime::LoraTurnBinding,
        lora_scratch: &mut flm_runtime::LoraEvalScratch,
    ) -> Result<(flm_engine::SessionState, Vec<f32>), String> {
        if let Some(plan) = prompt_plan
            && plan.has_media()
            && prompt_plan_media_supported_by_model(&engine.model, plan)
        {
            let (effective_plan, owned_media) =
                flm_engine::prefill::multimodal::resolve_dynamic_media_plan_and_embeddings(
                    &engine.model,
                    plan,
                    &[],
                )
                .map_err(|e| e.to_string())?;
            let media_refs: Vec<&[f32]> = owned_media.iter().map(Vec::as_slice).collect();
            let mut session = engine.create_session().map_err(|e| e.to_string())?;
            session.set_cpu_logits_required(true);
            let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
            engine
                .prefill_plan_with_media(
                    effective_plan.as_ref(),
                    &media_refs,
                    &mut session,
                    Some(engine.prefill_chunk_size),
                    &mut logits,
                )
                .map_err(|e| e.to_string())?;
            {
                let mut guard = self.last_prompt_plan.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "last_prompt_plan mutex poisoned; recovering");
                    poisoned.into_inner()
                });
                *guard = Some(effective_plan.into_owned());
            }
            record_current_turn_prefilled_tokens(session.step);
            return Ok((session, logits));
        }
        let active_digest = lora_binding.adapter_identity(Some(prompt_tokens)).digest();
        if let Some(sid) = session_id {
            let cached = {
                let guard = self.session_states.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                    poisoned.into_inner()
                });
                guard.get(sid).and_then(|entry| {
                    if entry.adapter_digest == active_digest
                        && entry.state.step > 0
                        && entry.state.step <= prompt_tokens.len()
                        && entry.state.token_history.len() == entry.state.step
                        && prompt_tokens.starts_with(&entry.state.token_history)
                        && (entry.state.step < prompt_tokens.len() || !entry.last_logits.is_empty())
                    {
                        Some((entry.state.fork_cow(), entry.last_logits.clone()))
                    } else {
                        None
                    }
                })
            };
            if let Some((cached_snapshot, mut reused_logits)) = cached {
                let mut reused_state = engine.create_session().map_err(|e| e.to_string())?;
                reused_state
                    .try_restore(&cached_snapshot)
                    .map_err(|e| e.to_string())?;
                reused_state.set_cpu_logits_required(true);
                let reused_len = reused_state.step;
                let suffix = prompt_tokens.get(reused_len..).unwrap_or(&[]);
                if !suffix.is_empty() {
                    reused_logits.resize(engine.model.config.vocab_size, 0.0_f32);
                    lora_binding
                        .prefill_chunk_with_lora(
                            &engine.model,
                            flm_runtime::LoraPrefillChunk {
                                full_prompt_tokens: prompt_tokens,
                                chunk_start_pos: reused_len,
                                chunk: suffix,
                                chunk_size: engine.prefill_chunk_size,
                                out_logits: Some(&mut reused_logits),
                            },
                            &mut reused_state,
                        )
                        .map_err(|err| err.to_string())?;
                    let suffix_model = lora_binding
                        .model_for_context(&engine.model, prompt_tokens)
                        .map_err(|err| err.to_string())?;
                    lora_binding
                        .apply_lm_head_for_context(
                            &suffix_model,
                            &mut reused_state,
                            &mut reused_logits,
                            prompt_tokens,
                            lora_scratch,
                        )
                        .map_err(|err| err.to_string())?;
                    Self::ensure_cpu_bound_lm_head_projected(
                        &suffix_model,
                        &mut reused_state,
                        &mut reused_logits,
                    );
                }
                reused_state.token_history.clear();
                reused_state.token_history.extend_from_slice(prompt_tokens);
                self.session_states
                    .lock()
                    .unwrap_or_else(|poisoned| {
                        tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                        poisoned.into_inner()
                    })
                    .insert(
                        sid.to_owned(),
                        ScopedSessionState::new(
                            active_digest,
                            reused_state.fork_cow(),
                            reused_logits.clone(),
                        ),
                    );
                self.record_cached_prefix_tokens_for_digest(Some(sid), active_digest, reused_len);
                record_current_turn_prefilled_tokens(reused_state.step);
                return Ok((reused_state, reused_logits));
            }
        }

        let mut session = engine.create_session().map_err(|e| e.to_string())?;
        session.set_cpu_logits_required(true);
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        let chunk_reused = self.prefill_sampler_session(
            engine,
            prompt_tokens,
            lora_binding,
            lora_scratch,
            &mut session,
            &mut logits,
        )?;
        session.token_history.clear();
        session.token_history.extend_from_slice(prompt_tokens);
        if let Some(sid) = session_id {
            let snapshot = session.fork_cow();
            self.session_states
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                    poisoned.into_inner()
                })
                .insert(
                    sid.to_owned(),
                    ScopedSessionState::new(active_digest, snapshot, logits.clone()),
                );
            if chunk_reused > 0 {
                self.record_cached_prefix_tokens_for_digest(Some(sid), active_digest, chunk_reused);
            }
        }
        record_current_turn_prefilled_tokens(session.step);
        Ok((session, logits))
    }

    fn decode_sampler_steps(
        &self,
        engine: &flm_engine::Engine,
        (prompt_tokens, prompt_plan, session_id, steps): (
            &[u32],
            Option<&flm_tokenizer::PromptPlan>,
            Option<&str>,
            usize,
        ),
        lora_binding: &flm_runtime::LoraTurnBinding,
        params: &flm_common::sampling::SamplingParams,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<(String, Vec<flm_common::sampling::SampleOutput>), String> {
        let mut lora_scratch = flm_runtime::LoraEvalScratch::new();
        lora_binding.prepare_scratch(engine.model.config.hidden_size, &mut lora_scratch);
        let (mut session, mut logits) = self.prepare_sampler_session_state(
            engine,
            prompt_tokens,
            prompt_plan,
            session_id,
            lora_binding,
            &mut lora_scratch,
        )?;
        let vocab_size = self.vocab_bound().max(64);
        let mut history = prompt_tokens.to_vec();
        let mut engine_params = flm_engine::SamplingParams::from_core_params(params);
        if let Some(constraint) = active_schema_constraint() {
            engine_params.schema_constraint = Some(constraint);
        }
        let mut workspace = flm_engine::SamplingWorkspace::new(vocab_size);
        let mut sample_outputs = Vec::with_capacity(steps);
        let mut full_output = String::new();
        let mut stream_decoder = flm_tokenizer::Utf8StreamDecoder::new();

        for step_idx in 0..steps {
            if logits.len() < vocab_size {
                logits.resize(vocab_size, 0.0);
            }
            let out = workspace
                .sample_token_with_output(&mut logits, &history, &engine_params)
                .map_err(|e| e.to_string())?;
            let token = out.token_id.get();
            history.push(token);
            sample_outputs.push(out);

            let piece = if let Some(ref tok) = self.tokenizer_override {
                tok.decode(&[token], false).map_err(|e| e.to_string())?
            } else {
                let token_bytes = engine
                    .tokenizer
                    .decode_bytes(&[token], false)
                    .map_err(|e| e.to_string())?;
                stream_decoder.push_bytes(&token_bytes)
            };
            full_output.push_str(&piece);
            if !callback(&piece, token)? {
                break;
            }
            if step_idx + 1 < steps {
                lora_binding
                    .decode_step_with_lora(&engine.model, token, &mut session, &mut logits)
                    .map_err(|err| err.to_string())?;
            }
        }
        if self.tokenizer_override.is_none() {
            let tail = stream_decoder.finish();
            if !tail.is_empty() {
                full_output.push_str(&tail);
                match engine.eos_token_id() {
                    Ok(eos) => {
                        let _keep_going = callback(&tail, eos)?;
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "eos_token_id unavailable when flushing sampler stream tail");
                    }
                }
            }
        }
        CURRENT_TURN_SAMPLE_OUTPUTS.with(|cell| {
            *cell.borrow_mut() = Some(sample_outputs.clone());
        });
        (*self.last_sample_outputs.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_sample_outputs mutex poisoned; recovering");
            poisoned.into_inner()
        }))
        .clone_from(&sample_outputs);
        Ok((full_output, sample_outputs))
    }
}

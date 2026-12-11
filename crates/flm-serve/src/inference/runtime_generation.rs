//! Runtime handle submission and immediate cancellation/drain helpers for [`super::RuntimeBackend`] (`P0-2`).

#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

use flm_common::GenerationConfig;
use flm_runtime::{GenerateRequest, SessionId};

use super::{
    RuntimeBackend,
    lora_cache::{ScopedCachedCount, resolve_effective_adapter_identity},
};

const CANCELLED_TAIL_DRAIN_BUDGET: Duration = Duration::from_millis(40);
const CANCELLED_TAIL_POLL_SLICE: Duration = Duration::from_millis(4);

struct ThreadWaker {
    thread: std::thread::Thread,
}

impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

fn recv_with_timeout(
    handle: &mut flm_runtime::GenerationHandle,
    timeout: Duration,
) -> Option<flm_runtime::TokenEvent> {
    let deadline = Instant::now() + timeout;
    let waker = std::task::Waker::from(Arc::new(ThreadWaker {
        thread: std::thread::current(),
    }));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut fut = std::pin::pin!(handle.recv());
    loop {
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(ev) => return ev,
            std::task::Poll::Pending => {
                let now = Instant::now();
                if now >= deadline {
                    return None;
                }
                let rem = deadline
                    .saturating_duration_since(now)
                    .min(CANCELLED_TAIL_POLL_SLICE);
                std::thread::park_timeout(rem);
            }
        }
    }
}

pub(crate) fn f64_to_f32_lossy(val: f64, fallback: f32) -> f32 {
    const SIGN_SHIFT_64: u32 = 63;
    const EXP_SHIFT_64: u32 = 52;
    const EXP_MASK_64: u64 = 0x7FF;
    const MANT_MASK_64: u64 = 0x000F_FFFF_FFFF_FFFF;
    const IMPLICIT_ONE_64: u64 = 1_u64 << 52;
    const SIGN_BIT_32: u32 = 0x8000_0000;
    const EXP_BIAS_DIFF: i32 = 1023 - 127;
    const EXP_MAX_FINITE_32: i32 = 254;
    const EXP_SUBNORMAL_FLOOR_32: i32 = -24;
    const SUBNORMAL_SHIFT_BASE: i32 = 30;
    const NORMAL_MANT_SHIFT: u32 = 52 - 23;
    const NORMAL_REM_MASK: u64 = (1_u64 << NORMAL_MANT_SHIFT) - 1;
    const NORMAL_HALF_WAY: u64 = 1_u64 << (NORMAL_MANT_SHIFT - 1);
    const EXP_INF_BITS_32: u32 = 0x7F80_0000;

    if !val.is_finite() {
        tracing::debug!(val, "non-finite f64 sampling scalar; using fallback");
        return fallback;
    }
    let bits = val.to_bits();
    let sign = if (bits >> SIGN_SHIFT_64) != 0 {
        SIGN_BIT_32
    } else {
        0
    };
    let Ok(exp64) = i32::try_from((bits >> EXP_SHIFT_64) & EXP_MASK_64) else {
        return fallback;
    };
    let mant64 = bits & MANT_MASK_64;
    if exp64 == 0 {
        return f32::from_bits(sign);
    }
    let exp32 = exp64 - EXP_BIAS_DIFF;
    if exp32 > EXP_MAX_FINITE_32 {
        tracing::debug!(
            val,
            "f64 sampling scalar overflows f32::MAX; using fallback"
        );
        return fallback;
    }
    if exp32 < EXP_SUBNORMAL_FLOOR_32 {
        return f32::from_bits(sign);
    }
    let sig53 = IMPLICIT_ONE_64 | mant64;
    if exp32 <= 0 {
        let Ok(shift) = u32::try_from(SUBNORMAL_SHIFT_BASE - exp32) else {
            return f32::from_bits(sign);
        };
        let shifted = sig53 >> shift;
        let rem = sig53 & ((1_u64 << shift) - 1);
        let half = 1_u64 << (shift - 1);
        let round_up = u64::from(rem > half || (rem == half && (shifted & 1) != 0));
        let Ok(mant32) = u32::try_from(shifted + round_up) else {
            return fallback;
        };
        return f32::from_bits(sign | mant32);
    }
    let shifted = sig53 >> NORMAL_MANT_SHIFT;
    let rem = sig53 & NORMAL_REM_MASK;
    let round_up =
        u64::from(rem > NORMAL_HALF_WAY || (rem == NORMAL_HALF_WAY && (shifted & 1) != 0));
    let rounded = shifted + round_up;
    let Ok(exp_minus_one) = u64::try_from(exp32 - 1) else {
        return fallback;
    };
    let Ok(body32) = u32::try_from((exp_minus_one << 23) + rounded) else {
        return fallback;
    };
    if body32 >= EXP_INF_BITS_32 {
        tracing::debug!(
            val,
            "f64 sampling scalar rounded to f32 infinity; using fallback"
        );
        return fallback;
    }
    f32::from_bits(sign | body32)
}

impl RuntimeBackend {
    pub(super) fn execute_runtime_generation(
        &self,
        prompt: &str,
        prompt_plan: Option<&flm_tokenizer::PromptPlan>,
        config: Option<&GenerationConfig>,
        (max_tokens, seed, greedy): (Option<usize>, Option<u64>, bool),
        session_id: Option<&str>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        use crate::backend::InferenceBackend as _;

        if let Some(active_params) = crate::inference::sampler_exec::active_sampling_params() {
            self.record_sampling_params(&active_params);
            if self.force_sampler_chain
                || crate::inference::sampler_exec::requires_direct_sampler_chain(&active_params)
            {
                return self.execute_sampled_completion_for_session(
                    prompt,
                    prompt_plan,
                    session_id,
                    max_tokens,
                    &active_params,
                    callback,
                );
            }
        } else if self.force_sampler_chain {
            let fallback_cfg = config.cloned().unwrap_or_else(|| self.default_gen_config());
            let fallback_params = flm_common::sampling::SamplingOptions::from_generation_config(
                &fallback_cfg,
                seed,
                greedy,
            )
            .to_sampling_params();
            return self.execute_sampled_completion_for_session(
                prompt,
                prompt_plan,
                session_id,
                max_tokens,
                &fallback_params,
                callback,
            );
        }

        let Some(ref rt) = self.runtime else {
            return Err("RuntimeBackend::generate_stream requires an attached Runtime".to_owned());
        };
        if let Some(ctx) = crate::inference::sampler_exec::active_lora_context()
            && !Arc::ptr_eq(&ctx.manager, rt.lora_manager())
        {
            let fallback_cfg = config.cloned().unwrap_or_else(|| self.default_gen_config());
            let fallback_params = crate::inference::sampler_exec::active_sampling_params()
                .unwrap_or_else(|| {
                    flm_common::sampling::SamplingOptions::from_generation_config(
                        &fallback_cfg,
                        seed,
                        greedy,
                    )
                    .to_sampling_params()
                });
            return self.execute_sampled_completion_for_session(
                prompt,
                prompt_plan,
                session_id,
                max_tokens,
                &fallback_params,
                callback,
            );
        }

        let real_tok = self.has_real_tokenizer();
        let engine = rt.engine();
        if let Some(plan) = prompt_plan
            && plan.has_media()
            && crate::inference::sampler_exec::prompt_plan_media_supported_by_model(
                &engine.model,
                plan,
            )
        {
            drop(engine);
            let fallback_cfg = config.cloned().unwrap_or_else(|| self.default_gen_config());
            let fallback_params = crate::inference::sampler_exec::active_sampling_params()
                .unwrap_or_else(|| {
                    flm_common::sampling::SamplingOptions::from_generation_config(
                        &fallback_cfg,
                        seed,
                        greedy,
                    )
                    .to_sampling_params()
                });
            return self.execute_sampled_completion_for_session(
                prompt,
                prompt_plan,
                session_id,
                max_tokens,
                &fallback_params,
                callback,
            );
        }
        let gen_cfg = config
            .cloned()
            .unwrap_or_else(|| engine.default_gen_config.clone());
        let temperature = f64_to_f32_lossy(gen_cfg.temperature, 0.7_f32);
        let top_p = Some(f64_to_f32_lossy(gen_cfg.top_p, 0.9_f32));
        let repetition_penalty = gen_cfg
            .repetition_penalty
            .map(|r| f64_to_f32_lossy(r, 1.0_f32));
        let plan_tokens = prompt_plan
            .map(flm_tokenizer::PromptPlan::flatten_tokens)
            .filter(|t| !t.is_empty());
        let resolved_tokens = match plan_tokens {
            Some(tokens) => tokens,
            None => self.encode(prompt, true)?,
        };
        let active_adapter =
            resolve_effective_adapter_identity(Some(rt.as_ref()), Some(&resolved_tokens))?;
        let config_fp = flm_runtime::ConfigFingerprint::from_config_with_adapter(
            &engine.model.config,
            active_adapter,
            None,
            engine.model.config.max_position_embeddings,
        );
        let request_lora =
            crate::inference::sampler_exec::active_lora_context().and_then(|ctx| ctx.request_lora);
        let effective_max_tokens = if real_tok {
            max_tokens
        } else {
            Some(max_tokens.map_or(2, |m| m.min(4)))
        };
        let active_tenant = crate::inference::sampler_exec::active_tenant_scope();
        let scope =
            match session_id.and_then(|sid| self.tenant_scope_for_session(&SessionId::new(sid))) {
                Some(sc) => sc.prefix_scope().clone(),
                None => flm_runtime::PrincipalScope::from_api_key(active_tenant.as_deref()),
            };
        let style = match self.chat_template_style() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "chat_template_style unavailable while assembling runtime stop_tokens");
                None
            }
        };
        let stop_tokens = crate::inference::template::resolve_runtime_stop_tokens(
            engine.tokenizer.as_ref(),
            style,
            &[],
        );
        drop(engine);

        let req = GenerateRequest {
            prompt: Some(prompt.to_owned()),
            prompt_tokens: Some(resolved_tokens),
            config_fingerprint: Some(config_fp),
            lora_adapters: request_lora,
            temperature,
            top_p,
            top_k: Some(gen_cfg.top_k),
            repetition_penalty,
            max_tokens: effective_max_tokens,
            seed,
            greedy,
            session_id: session_id.map(SessionId::new),
            scope,
            stop_tokens,
            ..GenerateRequest::default()
        };
        let active_digest = active_adapter.digest();
        let prior_cached = self.last_cached_prefix_tokens_for_digest(session_id, active_digest);
        if session_id.is_some() && prior_cached.is_none() {
            tracing::debug!(
                ?session_id,
                "no prior cached prefix tokens recorded for session and adapter digest"
            );
        }
        let mut handle = rt.submit(req).map_err(|err| err.to_string())?;
        self.drain_runtime_handle_events(
            &mut handle,
            session_id,
            active_digest,
            prior_cached,
            callback,
        )
    }

    pub(crate) fn record_cached_prefix_tokens_for_digest(
        &self,
        session_id: Option<&str>,
        adapter_digest: flm_runtime::AdapterSetDigest,
        count: usize,
    ) {
        if let Some(sid) = session_id {
            let mut guard = self
                .last_cached_tokens_by_session
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(
                        error = %poisoned,
                        "last_cached_tokens_by_session mutex poisoned; recovering"
                    );
                    poisoned.into_inner()
                });
            guard.insert(
                sid.to_owned(),
                ScopedCachedCount::new(adapter_digest, count),
            );
        } else {
            *self
                .last_anonymous_adapter_digest
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(
                        error = %poisoned,
                        "last_anonymous_adapter_digest mutex poisoned; recovering"
                    );
                    poisoned.into_inner()
                }) = adapter_digest;
            self.last_anonymous_cached_tokens
                .store(count, Ordering::Release);
        }
    }

    pub(crate) fn last_cached_prefix_tokens_for_digest(
        &self,
        session_id: Option<&str>,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> Option<usize> {
        if let Some(sid) = session_id {
            let guard = self
                .last_cached_tokens_by_session
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(
                        error = %poisoned,
                        "last_cached_tokens_by_session mutex poisoned; recovering"
                    );
                    poisoned.into_inner()
                });
            return guard
                .get(sid)
                .and_then(|entry| entry.count_if_matching(adapter_digest));
        }
        let stored = *self
            .last_anonymous_adapter_digest
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(
                    error = %poisoned,
                    "last_anonymous_adapter_digest mutex poisoned; recovering"
                );
                poisoned.into_inner()
            });
        (stored == adapter_digest)
            .then(|| self.last_anonymous_cached_tokens.load(Ordering::Relaxed))
    }

    fn drain_cancelled_tail_bounded(
        &self,
        handle: &mut flm_runtime::GenerationHandle,
        session_id: Option<&str>,
        adapter_digest: flm_runtime::AdapterSetDigest,
        prior_cached: Option<usize>,
    ) {
        let merge_cached = |reported: usize| -> usize {
            prior_cached.map_or(reported, |prior| reported.max(prior))
        };
        let deadline = Instant::now() + CANCELLED_TAIL_DRAIN_BUDGET;
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let Some(tail_ev) = recv_with_timeout(handle, deadline.saturating_duration_since(now))
            else {
                break;
            };
            match tail_ev {
                flm_runtime::TokenEvent::Done { usage, .. } => {
                    let n = merge_cached(usage.cached_tokens.map_or(0, |c| c as usize));
                    self.record_cached_prefix_tokens_for_digest(session_id, adapter_digest, n);
                    break;
                }
                flm_runtime::TokenEvent::Prefilled { cached_tokens, .. } => {
                    let n = merge_cached(cached_tokens as usize);
                    self.record_cached_prefix_tokens_for_digest(session_id, adapter_digest, n);
                }
                flm_runtime::TokenEvent::Finished { .. } | flm_runtime::TokenEvent::Failed(_) => {
                    break;
                }
                _ => {}
            }
        }
        handle.abort();
    }

    pub(super) fn drain_runtime_handle_events(
        &self,
        handle: &mut flm_runtime::GenerationHandle,
        session_id: Option<&str>,
        adapter_digest: flm_runtime::AdapterSetDigest,
        prior_cached: Option<usize>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let mut full_output = String::new();
        let merge_cached = |reported: usize| -> usize {
            prior_cached.map_or(reported, |prior| reported.max(prior))
        };
        while let Some(ev) = handle.blocking_recv() {
            match ev {
                flm_runtime::TokenEvent::Delta { text, token, .. } => {
                    full_output.push_str(&text);
                    match callback(&text, token.get()) {
                        Ok(true) => {}
                        Ok(false) => {
                            handle.cancel();
                            self.drain_cancelled_tail_bounded(
                                handle,
                                session_id,
                                adapter_digest,
                                prior_cached,
                            );
                            return Ok(full_output);
                        }
                        Err(err) => {
                            handle.cancel();
                            self.drain_cancelled_tail_bounded(
                                handle,
                                session_id,
                                adapter_digest,
                                prior_cached,
                            );
                            return Err(err);
                        }
                    }
                }
                flm_runtime::TokenEvent::Token(text)
                | flm_runtime::TokenEvent::Reasoning { text } => {
                    full_output.push_str(&text);
                    match callback(&text, 0) {
                        Ok(true) => {}
                        Ok(false) => {
                            handle.cancel();
                            self.drain_cancelled_tail_bounded(
                                handle,
                                session_id,
                                adapter_digest,
                                prior_cached,
                            );
                            return Ok(full_output);
                        }
                        Err(err) => {
                            handle.cancel();
                            self.drain_cancelled_tail_bounded(
                                handle,
                                session_id,
                                adapter_digest,
                                prior_cached,
                            );
                            return Err(err);
                        }
                    }
                }
                flm_runtime::TokenEvent::Done { usage, .. } => {
                    let n = merge_cached(usage.cached_tokens.map_or(0, |c| c as usize));
                    self.record_cached_prefix_tokens_for_digest(session_id, adapter_digest, n);
                    break;
                }
                flm_runtime::TokenEvent::Finished { .. } => break,
                flm_runtime::TokenEvent::Failed(err) => {
                    handle.cancel();
                    return Err(err.to_string());
                }
                flm_runtime::TokenEvent::Prefilled { cached_tokens, .. } => {
                    let n = merge_cached(cached_tokens as usize);
                    self.record_cached_prefix_tokens_for_digest(session_id, adapter_digest, n);
                }
                flm_runtime::TokenEvent::Accepted { .. }
                | flm_runtime::TokenEvent::QueuePositionUpdate { .. }
                | flm_runtime::TokenEvent::Queued { .. }
                | flm_runtime::TokenEvent::PrefillStarted { .. }
                | flm_runtime::TokenEvent::PrefillProgress { .. }
                | flm_runtime::TokenEvent::Yielded { .. }
                | flm_runtime::TokenEvent::TtftBreakdown { .. }
                | flm_runtime::TokenEvent::Stats(_) => {}
            }
        }
        Ok(full_output)
    }
}

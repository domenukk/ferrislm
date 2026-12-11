//! Synchronous native and asynchronous web decode drivers (`docs/design/gpu_and_streaming.md` §21.3, L21.8).

use flm_model::model::Model;

pub use super::seeded_model::build_seeded_random_model;
use crate::{
    reasoning_governor::{
        DecodeStream, ReasoningGovernor, collect_eos_token_ids, suppress_eos_logits,
    },
    state::SessionState,
    state_machine::{
        adapter::{GpuCompletion, NativePollCompletion, YieldBudget},
        machine::DecodeStateMachine,
        step::{DecodeStep, StepOutput},
    },
};

fn drive_sync(mut sm: DecodeStateMachine<'_>) -> flm_common::Result<u32> {
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(sm.submissions)
}

fn uses_unpooled_batched_moe_gpu_path(model: &Model, state: &SessionState) -> bool {
    !model.has_pure_recurrent_layers()
        && !model.requires_per_token_gpu_prefill()
        && model.expert_store.is_some()
        && !state.is_fully_resident
        && state.slot_pool.is_none()
        && state.coordinator.is_none()
        && !state.force_cpu
        && model
            .context
            .as_ref()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none()
}

/// Native synchronous decode driver returning the number of GPU queue submissions executed.
pub(crate) fn decode_step_native_returning_submissions(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<u32> {
    if uses_unpooled_batched_moe_gpu_path(model, state) {
        crate::prefill::gpu_batched::run_gpu_batched_impl(
            crate::prefill::ChunkedPrefill::new(crate::prefill::PrefillChunkSize::DEFAULT),
            model,
            std::slice::from_ref(&token),
            state,
            out_logits,
        )?;
        return Ok(1);
    }
    let sm = DecodeStateMachine::new(model, token, state, out_logits)?;
    drive_sync(sm)
}

/// Native synchronous decode driver.
///
/// Executes the decode state machine on a dedicated synchronous OS thread using blocking
/// fence synchronization (zero async executor overhead, conforming to `docs/design/application_surface.md` §15.4 Rule 15).
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if `out_logits.len != model.config.vocab_size`, or
/// [`flm_common::Error`] on compute failure or device loss.
pub fn decode_step_native(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    let submissions = decode_step_native_returning_submissions(model, token, state, out_logits)?;
    tracing::trace!(submissions, "decode_step_native completed");
    Ok(())
}

/// Native synchronous driver for an intermediate prefill token (`StepOutput::PrefillIntermediate`).
///
/// Updates KV caches and recurrent state without executing LM head projection or staging prerouter predictions.
///
/// # Errors
/// Returns [`flm_common::Error`] on compute failure or device loss.
pub fn prefill_intermediate_step_native(
    model: &Model,
    token: u32,
    state: &mut SessionState,
) -> flm_common::Result<()> {
    if uses_unpooled_batched_moe_gpu_path(model, state) {
        return crate::prefill::gpu_batched::run_gpu_batched_intermediate_impl(
            crate::prefill::ChunkedPrefill::new(crate::prefill::PrefillChunkSize::DEFAULT),
            model,
            std::slice::from_ref(&token),
            state,
        );
    }
    let sm =
        DecodeStateMachine::new_with_output(model, token, state, StepOutput::PrefillIntermediate)?;
    let submissions = drive_sync(sm)?;
    tracing::trace!(submissions, "prefill_intermediate_step_native completed");
    Ok(())
}

/// Web / async decode driver using a custom [`GpuCompletion`].
///
/// Executes the decode state machine suspending exclusively at the two designated
/// [`DecodeStep`] suspension points (`AwaitRouting` and `AwaitToken`).
///
/// # Errors
/// Returns [`flm_common::Error`] on compute failure or device loss.
pub async fn decode_step_async_with_waiter<W: GpuCompletion>(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
    waiter: &W,
) -> flm_common::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if uses_unpooled_batched_moe_gpu_path(model, state) {
        return decode_step_native(model, token, state, out_logits);
    }
    let mut sm = DecodeStateMachine::new(model, token, state, out_logits)?;
    if sm.is_cpu_fallback && sm.state.is_streaming_active() {
        let top_k = sm
            .model
            .config
            .num_experts_per_tok
            .min(crate::decode::helpers::MAX_STACK_ROUTER_READBACK);
        let mut stack_topk = [0u32; crate::decode::helpers::MAX_STACK_ROUTER_READBACK];
        let mut stack_experts =
            [flm_common::ExpertId::new(0); crate::decode::helpers::MAX_STACK_ROUTER_READBACK];
        for (layer_idx, plan) in sm.model.plans.iter().enumerate() {
            if plan.mlp == flm_common::MlpKind::Moe && top_k > 0 {
                let mut count = 0usize;
                if let Some(Some(prev)) = sm.state.model_state.prev_topk.get(layer_idx) {
                    for (&exp_id, dst) in prev.iter().zip(stack_topk.iter_mut()).take(top_k) {
                        *dst = u32::try_from(exp_id).map_err(|e| {
                            flm_common::Error::InvalidShape(format!("expert id {exp_id}: {e}"))
                        })?;
                        count += 1;
                    }
                }
                if count == 0 {
                    for (idx, dst) in stack_topk.iter_mut().enumerate().take(top_k) {
                        *dst = u32::try_from(idx).map_err(|e| {
                            flm_common::Error::InvalidShape(format!("index {idx}: {e}"))
                        })?;
                        count += 1;
                    }
                }
                let topk_slice = stack_topk.get(..count).ok_or_else(|| {
                    flm_common::Error::InvalidShape("topk_slice out of bounds".to_owned())
                })?;
                for (dst, &idx) in stack_experts.iter_mut().zip(topk_slice.iter()) {
                    let exp_usize = usize::try_from(idx).map_err(|e| {
                        flm_common::Error::InvalidShape(format!("expert id {idx}: {e}"))
                    })?;
                    *dst = flm_common::ExpertId::new(exp_usize);
                }
                let layer = flm_common::LayerIdx::new(layer_idx);
                let pending = crate::decode::helpers::begin_layer_residency_repairs(
                    sm.state, layer, topk_slice,
                )?
                .map(Box::new);
                crate::decode::helpers::complete_layer_residency_repairs_async(
                    sm.model,
                    sm.state,
                    layer,
                    topk_slice,
                    pending.as_deref(),
                )
                .await?;
                if let Some(coord) = sm.state.coordinator_mut()
                    && let Some(exp_slice) = stack_experts.get(..count)
                {
                    coord.unpin_layer(layer, exp_slice);
                }
            }
        }
    }
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_async(layer, waiter).await?,
            DecodeStep::AwaitToken => sm.wait_token_async(waiter).await?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

/// Web / async decode driver with default yielding async waiter.
///
/// # Errors
/// Returns [`flm_common::Error`] on compute failure or device loss.
pub async fn decode_step_async(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    decode_step_async_with_waiter(
        model,
        token,
        state,
        out_logits,
        &NativePollCompletion::new(),
    )
    .await
}

impl crate::Engine {
    /// Execute a single asynchronous decode step on this engine's model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on compute failure, invalid shape, or device loss.
    pub async fn decode_step_async(
        &self,
        token: u32,
        state: &mut SessionState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        decode_step_async(&self.model, token, state, out_logits).await
    }

    /// Execute a single synchronous decode step partitioned across `devices` according to `plan`
    /// (`docs/design/llama_cpp_parity.md` §2.7).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device buffers cannot be allocated or layer-range execution fails.
    pub fn decode_step_with_placement_plan(
        &self,
        devices: &[std::sync::Arc<dyn gpu_compute::ComputeDevice>],
        plan: &crate::device::DevicePlacementPlan,
        token: u32,
        state: &mut SessionState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<Vec<crate::state_machine::step::Stage>> {
        decode_step_with_placement_plan(&self.model, devices, plan, token, state, out_logits)
    }

    /// Execute asynchronous prompt prefill on this engine's model.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on compute failure, invalid shape, or device loss.
    pub async fn prefill_async(
        &self,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.model.has_pure_recurrent_layers() {
            return DecodeStateMachine::prefill(&self.model, tokens, state, out_logits);
        }
        let mut budget = YieldBudget::default_budget();
        crate::prefill::prefill_async_with_chunk_size_budget_and_progress(
            crate::prefill::AsyncPrefillRequest {
                model: &self.model,
                tokens,
                state,
                chunk_size: Some(self.prefill_chunk_size),
                out_logits,
            },
            &NativePollCompletion::new(),
            &mut budget,
            |_, _| true,
        )
        .await
    }

    /// Asynchronously generate tokens from `prompt`, invoking `on_token` for each generated token ID.
    ///
    /// Stops early if `on_token` returns `false`, if `max_tokens` are generated, or if the EOS token is produced.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if session creation, prefill, sampling, or decode fails.
    pub async fn generate_async<F>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        options: &crate::SamplingOptions,
        on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let mut budget = YieldBudget::default_budget();
        self.generate_async_with_budget(prompt, max_tokens, options, &mut budget, on_token)
            .await
    }

    /// Asynchronously generate tokens from `prompt` while enforcing a cooperative [`YieldBudget`] (`8 ms` default, `L67.2.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if aborted via `budget`, or if session creation, prefill, sampling, or decode fails.
    pub async fn generate_async_with_budget<F>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        options: &crate::SamplingOptions,
        budget: &mut YieldBudget,
        on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_async_with_budget_and_progress(
            prompt,
            max_tokens,
            options,
            budget,
            |_, _| true,
            on_token,
        )
        .await
    }

    /// Asynchronously generate tokens from `prompt` while enforcing a cooperative [`YieldBudget`] (`8 ms` default)
    /// and delivering prefill progress callbacks between chunks/steps (`L67.2.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if aborted via `budget`, or if session creation, prefill, sampling, or decode fails.
    pub async fn generate_async_with_budget_and_progress<F, P>(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        options: &crate::SamplingOptions,
        budget: &mut YieldBudget,
        on_progress: P,
        on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        if prompt.is_empty() || max_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut session = self.create_session()?;
        self.generate_async_with_session_budget_and_progress(
            (&mut session, budget),
            prompt,
            max_tokens,
            options,
            on_progress,
            on_token,
        )
        .await
    }

    /// Asynchronously generate tokens from `prompt` into an existing [`SessionState`], reusing any
    /// matching `session.token_history` prefix while enforcing a cooperative [`YieldBudget`] and
    /// delivering prefill progress callbacks (`L67.2.5`, `L67.3.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if aborted via `budget`, or if session creation, prefill, sampling, or decode fails.
    pub async fn generate_async_with_session_budget_and_progress<F, P>(
        &self,
        (session, budget): (&mut SessionState, &mut YieldBudget),
        prompt: &[u32],
        max_tokens: usize,
        options: &crate::SamplingOptions,
        on_progress: P,
        on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        let req = GovernedAsyncGenerateRequest {
            session,
            budget,
            prompt,
            max_tokens,
            options,
            governor: None,
        };
        self.generate_async_with_session_budget_progress_and_governor(req, on_progress, on_token)
            .await
    }

    /// Asynchronously generate tokens with an optional [`crate::reasoning_governor::ReasoningGovernor`],
    /// force-closing runaway thinking blocks and suppressing premature post-think EOS tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if aborted via `req.budget`, or if prefill, sampling, or decode fails.
    pub async fn generate_async_with_session_budget_progress_and_governor<F, P>(
        &self,
        req: GovernedAsyncGenerateRequest<'_>,
        on_progress: P,
        mut on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        self.generate_async_governed_inner(
            req,
            EmitDecodedText::Off,
            on_progress,
            |token, _text| on_token(token),
        )
        .await
    }

    /// Asynchronously generate tokens with an optional [`crate::reasoning_governor::ReasoningGovernor`],
    /// decoding each emitted token at most once and passing `(token_id, decoded_text)` to `on_token`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if aborted via `req.budget`, or if prefill, sampling,
    /// detokenization, or decode fails.
    pub async fn generate_async_with_session_budget_progress_governor_and_text<F, P>(
        &self,
        req: GovernedAsyncGenerateRequest<'_>,
        on_progress: P,
        on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32, &str) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        self.generate_async_governed_inner(req, EmitDecodedText::On, on_progress, on_token)
            .await
    }

    async fn generate_async_governed_inner<F, P>(
        &self,
        req: GovernedAsyncGenerateRequest<'_>,
        emit_text: EmitDecodedText,
        on_progress: P,
        mut on_token: F,
    ) -> flm_common::Result<Vec<u32>>
    where
        F: FnMut(u32, &str) -> bool,
        P: FnMut(usize, usize) -> bool,
    {
        if req.prompt.is_empty() || req.max_tokens == 0 {
            return Ok(Vec::new());
        }
        let session = req.session;
        let budget = req.budget;
        let reuse_len = if !session.token_history.is_empty()
            && req.prompt.len() > session.token_history.len()
            && req.prompt.starts_with(&session.token_history)
            && session.step == session.token_history.len()
        {
            session.token_history.len()
        } else {
            if session.step > 0 || !session.token_history.is_empty() {
                session.reset();
            }
            0
        };
        let delta_prompt = req.prompt.get(reuse_len..).unwrap_or(req.prompt);
        // Clear stale fast-argmax pointer tracking before allocating a fresh logits buffer so
        // allocator address reuse across cached-prefix turns never skips unselected-logit fill.
        session.clear_fast_logits_cache();
        let mut logits = vec![0.0f32; self.model.config.vocab_size];
        let options = req.options.with_resolved_seed();
        let first_token_greedy = self.first_token_greedy();
        let first_step_opts = options.for_step(true, first_token_greedy);
        session.set_sampling_options(first_step_opts);
        session.set_cpu_logits_required(crate::sampling::InlineSamplingPlan::requires_host_logits(
            &first_step_opts,
        ));
        budget.maybe_yield().await?;
        crate::prefill::prefill_async_with_chunk_size_budget_and_progress(
            crate::prefill::AsyncPrefillRequest {
                model: &self.model,
                tokens: delta_prompt,
                state: session,
                chunk_size: Some(self.prefill_chunk_size),
                out_logits: &mut logits,
            },
            &NativePollCompletion::new(),
            budget,
            on_progress,
        )
        .await?;
        #[cfg(target_arch = "wasm32")]
        self.model.context.reclaim_ephemeral_buffers();

        let eos_id = self.eos_token_id()?;
        let eos_ids = collect_eos_token_ids(eos_id, self.tokenizer.as_ref());
        let mut decode_stream = match (req.governor, emit_text) {
            (Some(gov), _) => Some(DecodeStream::with_governor(gov)),
            (None, EmitDecodedText::On) => Some(DecodeStream::new()),
            (None, EmitDecodedText::Off) => None,
        };
        let mut token_bytes = Vec::with_capacity(GOVERNOR_DECODE_SCRATCH_BYTES);
        let mut decoded_text = String::with_capacity(GOVERNOR_DECODE_SCRATCH_BYTES);
        let mut suppressed_eos_attempts: usize = 0;
        let mut generated = Vec::with_capacity(req.max_tokens);
        let mut is_first = true;

        for step_idx in 0..req.max_tokens {
            budget.maybe_yield().await?;
            let forced = decode_stream
                .as_mut()
                .and_then(DecodeStream::next_forced_token);
            let token = if let Some(forced_tok) = forced {
                suppressed_eos_attempts = 0;
                forced_tok
            } else {
                if decode_stream
                    .as_ref()
                    .is_some_and(DecodeStream::needs_post_think_eos_suppression)
                {
                    suppress_eos_logits(&mut logits, &eos_ids);
                    crate::sampling::invalidate_fast_gpu_argmax_for_ptr(logits.as_ptr() as usize);
                }
                let step_opts = options.for_step(is_first, first_token_greedy);
                match session.sample_token_step_with_workspace(
                    &mut logits,
                    &session.token_history,
                    &step_opts,
                    None,
                    None,
                ) {
                    Ok(t) => t,
                    Err(err) => {
                        session.handle_nan_poisoning();
                        return Err(err);
                    }
                }
            };
            is_first = false;

            if forced.is_none() {
                if token == eos_id || self.tokenizer.is_eos(token) {
                    if !decode_stream
                        .as_ref()
                        .is_some_and(DecodeStream::needs_post_think_eos_suppression)
                    {
                        break;
                    }
                    suppressed_eos_attempts = suppressed_eos_attempts.saturating_add(1);
                    if suppressed_eos_attempts >= MAX_SUPPRESSED_EOS_ATTEMPTS {
                        tracing::warn!(token, suppressed_eos_attempts, "EOS cap reached");
                        break;
                    }
                    continue;
                }
                suppressed_eos_attempts = 0;
            }

            let emitted_text: &str = match emit_text {
                EmitDecodedText::On => {
                    token_bytes.clear();
                    self.tokenizer.decode_into(
                        std::slice::from_ref(&token),
                        flm_tokenizer::DecodeOptions::KEEP_SPECIAL,
                        &mut token_bytes,
                    )?;
                    decoded_text.clear();
                    if let Some(stream) = decode_stream.as_mut() {
                        stream.push_bytes_into(&token_bytes, &mut decoded_text);
                        if forced.is_none()
                            && stream.is_governor_configured()
                            && let Some(reason) = stream.observe_decoded_token(
                                token,
                                &decoded_text,
                                self.tokenizer.as_ref(),
                            )
                        {
                            tracing::trace!(
                                ?reason,
                                step_idx,
                                "Queued forced close in async decode"
                            );
                        }
                    }
                    &decoded_text
                }
                EmitDecodedText::Off => {
                    if forced.is_none()
                        && let Some(stream) = decode_stream.as_mut()
                        && let Some(reason) = stream.observe_token_with_tokenizer(
                            self.tokenizer.as_ref(),
                            token,
                            &mut token_bytes,
                            &mut decoded_text,
                        )
                    {
                        tracing::trace!(?reason, step_idx, "Queued forced close in async decode");
                    }
                    ""
                }
            };

            generated.push(token);
            if !on_token(token, emitted_text) || step_idx + 1 >= req.max_tokens {
                break;
            }

            let next_options = options.for_step(false, first_token_greedy);
            session.set_sampling_options(next_options);
            let next_needs_cpu =
                crate::sampling::InlineSamplingPlan::requires_host_logits(&next_options)
                    || decode_stream
                        .as_ref()
                        .is_some_and(DecodeStream::needs_post_think_eos_suppression);
            session.set_cpu_logits_required(next_needs_cpu);

            if let Err(err) = self.decode_step_async(token, session, &mut logits).await {
                if matches!(err, flm_common::Error::NanPoisoning(_)) {
                    session.handle_nan_poisoning();
                }
                if matches!(&err, flm_common::Error::Tensor(m) if m.contains(MAX_POS_EMBEDDINGS_ERR_SUBSTR))
                {
                    break;
                }
                return Err(err);
            }
            #[cfg(target_arch = "wasm32")]
            if (step_idx + 1).is_multiple_of(WASM_DECODE_RECLAIM_INTERVAL_STEPS) {
                self.model.context.reclaim_ephemeral_buffers();
            }
        }
        Ok(generated)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitDecodedText {
    Off,
    On,
}

/// Strongly-typed parameters for governed asynchronous token generation.
#[derive(Debug)]
pub struct GovernedAsyncGenerateRequest<'a> {
    /// Session state reused across matching `token_history` prefixes.
    pub session: &'a mut SessionState,
    /// Cooperative yield budget bounding work between async suspension points.
    pub budget: &'a mut YieldBudget,
    /// Prompt token IDs to prefill.
    pub prompt: &'a [u32],
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// Sampling configuration for token selection.
    pub options: &'a crate::SamplingOptions,
    /// Optional decode-level reasoning governor for forced close and post-think EOS suppression.
    pub governor: Option<ReasoningGovernor>,
}

const GOVERNOR_DECODE_SCRATCH_BYTES: usize = 32;
const MAX_SUPPRESSED_EOS_ATTEMPTS: usize = 2;
const MAX_POS_EMBEDDINGS_ERR_SUBSTR: &str = "reaches or exceeds maximum position embeddings";

#[cfg(target_arch = "wasm32")]
const WASM_DECODE_RECLAIM_INTERVAL_STEPS: usize = 16;

fn write_host_hidden(
    buf: &dyn gpu_compute::DeviceBuffer,
    hidden: &[f32],
    role: &str,
) -> flm_common::Result<()> {
    buf.write_bytes(0, bytemuck::cast_slice(hidden))
        .map_err(|e| flm_common::Error::Compute(format!("{role} write_bytes failed: {e}")))
}

fn read_host_hidden(
    buf: &dyn gpu_compute::DeviceBuffer,
    hidden: &mut [f32],
    role: &str,
) -> flm_common::Result<()> {
    buf.read_bytes(0, bytemuck::cast_slice_mut(hidden))
        .map_err(|e| flm_common::Error::Compute(format!("{role} read_bytes failed: {e}")))
}

fn placement_device_buf<'a>(
    bufs: &'a [std::sync::Arc<dyn gpu_compute::DeviceBuffer>],
    device: usize,
    role: &str,
) -> flm_common::Result<&'a dyn gpu_compute::DeviceBuffer> {
    bufs.get(device)
        .map(std::sync::Arc::as_ref)
        .ok_or_else(|| flm_common::Error::Config(format!("{role} device {device} out of bounds")))
}

/// Executes a single-token decode pass partitioned across `devices` according to `plan`.
///
/// Records and executes each [`crate::state_machine::step::Stage`] (including
/// [`crate::state_machine::step::Stage::DeviceHop`] activation buffer transfers at range boundaries)
/// and writes the resulting vocabulary logits into `out_logits`.
///
/// # Errors
/// Returns [`flm_common::Error`] if device buffers cannot be allocated, layer-range execution fails,
/// or `out_logits` has an invalid length.
pub fn decode_step_with_placement_plan(
    model: &Model,
    devices: &[std::sync::Arc<dyn gpu_compute::ComputeDevice>],
    plan: &crate::device::DevicePlacementPlan,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<Vec<crate::state_machine::step::Stage>> {
    if devices.is_empty() {
        return Err(flm_common::Error::Config(
            "decode_step_with_placement_plan requires at least one device".to_owned(),
        ));
    }
    let hidden_size = model.config.hidden_size;
    let activation_bytes = hidden_size.saturating_mul(size_of::<f32>());
    let activation_bytes_u64 = u64::try_from(activation_bytes.max(4))
        .map_err(|e| flm_common::Error::InvalidShape(format!("activation_bytes overflow: {e}")))?;
    let stages = plan.to_stages(hidden_size, 1);

    let mut device_activation_bufs = Vec::with_capacity(devices.len());
    for dev in devices {
        let buf = dev
            .alloc(&gpu_compute::buffer::BufferDesc::storage(
                activation_bytes_u64,
            ))
            .map_err(|e| flm_common::Error::Compute(format!("alloc hop buffer failed: {e}")))?;
        device_activation_bufs.push(buf);
    }

    let mut host_hidden = vec![0.0f32; hidden_size];
    let seq_pos = state.step;
    let mut h_norm = vec![0.0f32; hidden_size];
    let mut h_attn = vec![0.0f32; hidden_size];
    let mut m_in = vec![0.0f32; hidden_size];
    let mut h_mlp = vec![0.0f32; hidden_size];

    for stage in &stages {
        match *stage {
            crate::state_machine::step::Stage::Embed { device } => {
                model
                    .word_embeddings
                    .embed_gather(&[token], None, &mut host_hidden)?;
                if let Some(ext) = model.gemma4_ext.as_deref() {
                    for val in &mut host_hidden {
                        *val *= ext.embed_scale;
                    }
                } else if let Some(mult) = model.embedding_multiplier() {
                    for val in &mut host_hidden {
                        *val *= mult;
                    }
                }
                let embed_buf = placement_device_buf(&device_activation_bufs, device, "embed")?;
                write_host_hidden(embed_buf, &host_hidden, "embed")?;
            }
            crate::state_machine::step::Stage::DeviceHop { from, to, bytes } => {
                let src_buf = placement_device_buf(&device_activation_bufs, from, "source")?;
                let dst_buf = placement_device_buf(&device_activation_bufs, to, "destination")?;
                crate::state_machine::step::execute_device_hop_buffer(src_buf, dst_buf, bytes)?;
            }
            crate::state_machine::step::Stage::LayerRange {
                start,
                end,
                device: dev_idx,
            } => {
                let dev_buf = placement_device_buf(&device_activation_bufs, dev_idx, "range")?;
                read_host_hidden(dev_buf, &mut host_hidden, "range")?;
                let req = crate::device::RemoteLayerRangeRequest {
                    start_layer: start,
                    end_layer: end,
                    seq_pos,
                    batch_tokens: 1,
                    hidden_size,
                    hidden_state: host_hidden.clone(),
                    session_id: None,
                    tokens: None,
                    capture_speculative_snapshots: false,
                };
                let resp = crate::device::execute_local_layer_range_forward(
                    &req,
                    dev_idx,
                    |l_idx, _, h| {
                        let Some(layer) = model.layers.get(l_idx) else {
                            return Err(flm_common::Error::Config(format!(
                                "layer {l_idx} out of bounds"
                            )));
                        };
                        let Some(layer_state) = state.model_state.layers.get_mut(l_idx) else {
                            return Err(flm_common::Error::Config(format!(
                                "layer {l_idx}: missing execution state"
                            )));
                        };
                        let mut layer_scratch = flm_model::model::LayerTokenScratch {
                            h_norm: &mut h_norm,
                            h_attn: &mut h_attn,
                            m_in: &mut m_in,
                            h_mlp: &mut h_mlp,
                        };
                        layer.forward_token(
                            h,
                            layer_state,
                            model.residual_multiplier(),
                            &mut layer_scratch,
                        )?;
                        Model::apply_t1_guard_bound(
                            h,
                            &model.clip_guard_counter,
                            model.hidden_clip,
                        );
                        Ok(())
                    },
                )?;
                host_hidden.copy_from_slice(&resp.hidden_state);
                write_host_hidden(dev_buf, &host_hidden, "range")?;
            }
            crate::state_machine::step::Stage::Head { device } => {
                let head_buf = placement_device_buf(&device_activation_bufs, device, "head")?;
                read_host_hidden(head_buf, &mut host_hidden, "head")?;
                let mut final_normed = vec![0.0f32; hidden_size];
                model.norm.forward(&host_hidden, &mut final_normed);
                model.project_final_head(&final_normed, out_logits);
            }
        }
    }

    state.step += 1;
    state.token_history.push(token);
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use core::future::Future;
    use std::sync::Arc;

    use flm_model::ModelConfig;
    use flm_tokenizer::BpeTokenizer;

    use super::build_seeded_random_model;
    use crate::{Engine, SamplingOptions, decode_step, prefill};

    const DEFAULT_DRIVER_TEST_SEED: u64 = 0x5EED_CAFE_F00D_0001;

    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut cx = core::task::Context::from_waker(std::task::Waker::noop());
        let mut pinned = std::pin::pin!(fut);
        loop {
            if let core::task::Poll::Ready(out) = pinned.as_mut().poll(&mut cx) {
                return out;
            }
        }
    }

    #[test]
    fn test_async_engine_generate_bit_exact_parity() {
        let mut config =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .expect("TinyModelSpec config must parse");
        config.num_hidden_layers = 2;
        config.hidden_size = 64;
        config.num_attention_heads = 4;
        config.num_key_value_heads = 4;
        config.head_dim = 16;
        config.intermediate_size = 128;
        config.moe_intermediate_size = 64;
        config.moe_shared_expert_intermediate_size = 64;
        config.num_experts = 4;
        config.num_experts_per_tok = 2;
        config.vocab_size = 64;
        config.max_position_embeddings = 128;

        let device: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::wgpu::WgpuDevice::new()
        {
            Ok(dev) => Arc::new(dev),
            Err(err) => {
                tracing::warn!(?err, "WgpuDevice unavailable; skipping test");
                return;
            }
        };

        let model = Arc::new(build_seeded_random_model(
            device,
            &config,
            DEFAULT_DRIVER_TEST_SEED,
        ));
        let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let engine = Engine::new(model, tokenizer, flm_common::GenerationConfig::default())
            .expect("engine construction for driver parity test")
            .with_force_cpu(true)
            .with_prefill_chunk_size(crate::PrefillChunkSize::new(1).expect("non-zero chunk size"));

        let prompt = [1u32, 2u32, 3u32];
        let options = SamplingOptions {
            temperature: 0.0,
            top_k: Some(1),
            top_p: Some(1.0),
            repetition_penalty: None,
            seed: Some(12345),
            greedy: true,
            ..Default::default()
        };

        // Verify prefill + decode_step logits bit-exact parity
        let mut sync_state = engine.create_session().expect("create_session sync");
        let mut async_state = engine.create_session().expect("create_session async");
        let mut sync_logits = vec![0.0f32; config.vocab_size];
        let mut async_logits = vec![0.0f32; config.vocab_size];

        prefill(
            &engine.model,
            &prompt,
            &mut sync_state,
            Some(engine.prefill_chunk_size),
            &mut sync_logits,
        )
        .expect("sync prefill");
        block_on(engine.prefill_async(&prompt, &mut async_state, &mut async_logits))
            .expect("async prefill");

        let sync_prefill_bits: Vec<u32> = sync_logits.iter().map(|v| v.to_bits()).collect();
        let async_prefill_bits: Vec<u32> = async_logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(sync_prefill_bits, async_prefill_bits);

        decode_step(&engine.model, 4, &mut sync_state, &mut sync_logits).expect("sync decode_step");
        block_on(engine.decode_step_async(4, &mut async_state, &mut async_logits))
            .expect("async decode_step");

        let sync_decode_bits: Vec<u32> = sync_logits.iter().map(|v| v.to_bits()).collect();
        let async_decode_bits: Vec<u32> = async_logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(sync_decode_bits, async_decode_bits);

        // Verify full token generation sequence parity between synchronous generator and generate_async
        let sync_tokens: Vec<u32> = engine
            .generator(&prompt, None, Some(4), options.seed, options.greedy)
            .expect("sync generator")
            .map(|r| r.expect("sync token"))
            .collect();

        let mut streamed_tokens = Vec::new();
        let async_tokens = block_on(engine.generate_async(&prompt, 4, &options, |tok| {
            streamed_tokens.push(tok);
            true
        }))
        .expect("async generate");

        assert_eq!(sync_tokens, async_tokens);
        assert_eq!(sync_tokens, streamed_tokens);
    }
}

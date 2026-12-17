//! Cooperative async prefill with yield budgeting and progress delivery (`L67.2.5`).

use flm_model::model::Model;

use crate::state::SessionState;

/// Asynchronously process prompt tokens and update session state.
///
/// Uses [`crate::DecodeStateMachine`] and a [`crate::state_machine::GpuCompletion`] adapter.
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error.
pub async fn prefill_async<W: crate::state_machine::GpuCompletion>(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: &mut [f32],
    waiter: &W,
) -> flm_common::Result<()> {
    let mut budget = crate::state_machine::YieldBudget::default_budget();
    prefill_async_with_budget(model, tokens, state, out_logits, waiter, &mut budget).await
}

/// Asynchronously process prompt tokens with an active [`crate::state_machine::YieldBudget`].
///
/// Uses [`crate::DecodeStateMachine`] and a [`crate::state_machine::GpuCompletion`] adapter.
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error or is aborted.
pub async fn prefill_async_with_budget<W: crate::state_machine::GpuCompletion>(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: &mut [f32],
    waiter: &W,
    budget: &mut crate::state_machine::YieldBudget,
) -> flm_common::Result<()> {
    prefill_async_with_budget_and_progress(
        model,
        tokens,
        state,
        out_logits,
        waiter,
        budget,
        |_, _| true,
    )
    .await
}

/// Asynchronously process prompt tokens with cooperative [`crate::state_machine::YieldBudget`]
/// and deliver progress messages between prefill steps (`L67.2.5`).
///
/// `on_progress(processed_tokens, total_tokens)` is invoked at step boundaries.
/// If `on_progress` returns `false`, prefill aborts immediately.
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error or is aborted.
pub async fn prefill_async_with_budget_and_progress<W, P>(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: &mut [f32],
    waiter: &W,
    budget: &mut crate::state_machine::YieldBudget,
    on_progress: P,
) -> flm_common::Result<()>
where
    W: crate::state_machine::GpuCompletion,
    P: FnMut(usize, usize) -> bool,
{
    prefill_async_with_chunk_size_budget_and_progress(
        AsyncPrefillRequest {
            model,
            tokens,
            state,
            chunk_size: None,
            out_logits,
        },
        waiter,
        budget,
        on_progress,
    )
    .await
}

/// Cohesive parameter struct for [`prefill_async_with_chunk_size_budget_and_progress`].
#[derive(Debug)]
pub struct AsyncPrefillRequest<'a> {
    /// Model to evaluate.
    pub model: &'a Model,
    /// Prompt token IDs to prefill.
    pub tokens: &'a [u32],
    /// Mutable session KV/recurrent state.
    pub state: &'a mut SessionState,
    /// Optional explicit chunk size override.
    pub chunk_size: Option<super::PrefillChunkSize>,
    /// Output buffer receiving the final token's vocabulary logits.
    pub out_logits: &'a mut [f32],
}

/// Asynchronously process prompt tokens with an optional [`super::PrefillChunkSize`], cooperative
/// [`crate::state_machine::YieldBudget`], and progress delivery between prefill chunks/steps (`L67.2.5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `out_logits` length does not match model vocab size,
/// or if model forward evaluation encounters an error or is aborted.
pub async fn prefill_async_with_chunk_size_budget_and_progress<W, P>(
    req: AsyncPrefillRequest<'_>,
    waiter: &W,
    budget: &mut crate::state_machine::YieldBudget,
    mut on_progress: P,
) -> flm_common::Result<()>
where
    W: crate::state_machine::GpuCompletion,
    P: FnMut(usize, usize) -> bool,
{
    let AsyncPrefillRequest {
        model,
        tokens,
        state,
        chunk_size,
        out_logits,
    } = req;
    if tokens.is_empty() {
        return Ok(());
    }

    if model.context.is_lost() {
        return Err(flm_common::Error::DeviceLost(
            "compute device is lost".to_owned(),
        ));
    }

    if out_logits.len() != model.config.vocab_size {
        return Err(flm_common::Error::InvalidShape(format!(
            "Output logits buffer length ({}) does not match model vocab size ({})",
            out_logits.len(),
            model.config.vocab_size
        )));
    }

    state.token_history.reserve(tokens.len());

    let total = tokens.len();

    #[cfg(not(target_arch = "wasm32"))]
    {
        const CPU_DEVICE_NAME: &str = "cpu";
        #[cfg(feature = "wgpu")]
        let is_wgpu_device = model
            .context
            .as_any()
            .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
            .is_some();
        #[cfg(not(feature = "wgpu"))]
        let is_wgpu_device = false;
        let can_use_batched_gpu = !state.force_cpu
            && model.context.name() != CPU_DEVICE_NAME
            && (model.context.supports_spirv() || is_wgpu_device);
        let effective_chunk_size = super::derive_effective_prefill_chunk_size(model, chunk_size);
        let chunk_cap = effective_chunk_size
            .get()
            .clamp(1, super::MAX_CANCELLATION_CHUNK_TOKENS);
        let gpu_capacity_ready = if can_use_batched_gpu && chunk_cap > 1 {
            match state.ensure_gpu_capacity(model, tokens.len()) {
                Ok(_gpu) => true,
                Err(err) => {
                    tracing::debug!(error = %err, "prefill ensure_gpu_capacity fell back to token loop");
                    false
                }
            }
        } else {
            false
        };
        if gpu_capacity_ready {
            crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_logits.as_ptr() as usize);
            state.last_sampled_token = None;
            let mut processed = 0usize;
            while processed < total {
                budget.maybe_yield().await?;
                if !on_progress(processed, total) {
                    return Err(flm_common::Error::Compute(
                        crate::state_machine::adapter::ERR_YIELD_BUDGET_ABORTED.to_owned(),
                    ));
                }
                let end = processed.saturating_add(chunk_cap).min(total);
                let chunk = tokens.get(processed..end).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "prefill token slice {processed}..{end} out of bounds for length {total}"
                    ))
                })?;
                let step_chunk_size = super::PrefillChunkSize::new(chunk.len())?;
                if end < total {
                    super::ChunkedPrefill::new(step_chunk_size)
                        .run_gpu_batched_intermediate(model, chunk, state)?;
                } else {
                    let prev_cpu_logits = state.is_cpu_logits_required();
                    state.set_cpu_logits_required(true);
                    let res = super::ChunkedPrefill::new(step_chunk_size)
                        .run_gpu_batched(model, chunk, state, out_logits);
                    state.set_cpu_logits_required(prev_cpu_logits);
                    res?;
                }
                processed = end;
            }
            state.device_state_dirty = crate::state::DeviceSyncState::Dirty;
            if !state.is_resident_mode_fully_resident()
                && !state.is_prerouter_staged()
                && model.has_prerouter()
            {
                if let Some(ref gpu) = state.gpu_state {
                    state
                        .model_state
                        .last_hidden
                        .resize(model.config.hidden_size, 0.0);
                    if let Err(err) = gpu.h_buf.read_into(&mut state.model_state.last_hidden) {
                        tracing::warn!(
                            error = %err,
                            "Failed to read back final prefill hidden state for prerouter staging"
                        );
                    }
                }
                state.stage_prerouter(model);
                let _prefetched = state.trigger_prerouter_prefetch_all_with_model(model)?;
            }
            let prerouter_required = model.has_prerouter()
                && state.is_streaming_active()
                && !state
                    .oracle
                    .as_ref()
                    .is_some_and(crate::oracle::PrerouterOracle::is_fault_injected);
            if prerouter_required && !state.is_prerouter_staged() {
                return Err(flm_common::Error::InvalidShape(
                    "Prerouter predictions were not staged after final prefill token".to_owned(),
                ));
            }
            if !on_progress(total, total) {
                return Err(flm_common::Error::Compute(
                    crate::state_machine::adapter::ERR_YIELD_BUDGET_ABORTED.to_owned(),
                ));
            }
            return Ok(());
        }
    }
    if chunk_size.is_none() {
        tracing::trace!("prefill_async using default chunk size");
    }

    #[cfg(target_arch = "wasm32")]
    let mut has_unwaited_prefill_submissions = false;
    let loop_res: flm_common::Result<()> = async {
        for (idx, &token) in tokens.iter().enumerate() {
            budget.maybe_yield().await?;
            if !on_progress(idx, total) {
                return Err(flm_common::Error::Compute(
                    crate::state_machine::adapter::ERR_YIELD_BUDGET_ABORTED.to_owned(),
                ));
            }
            let is_intermediate = idx + 1 < total;
            let output = if is_intermediate {
                crate::StepOutput::PrefillIntermediate
            } else {
                crate::StepOutput::Logits(crate::LogitsMut::new(out_logits))
            };
            run_prefill_token_step(model, token, state, output, waiter).await?;
            #[cfg(target_arch = "wasm32")]
            if is_intermediate {
                has_unwaited_prefill_submissions = true;
                if (idx + 1).is_multiple_of(WASM_PREFILL_RECLAIM_INTERVAL_TOKENS) {
                    if let Some(gpu) = state.gpu_state.as_deref() {
                        drain_wasm_prefill_queue(model, gpu, waiter).await?;
                    }
                    has_unwaited_prefill_submissions = false;
                    model.context.reclaim_ephemeral_buffers();
                }
            } else {
                has_unwaited_prefill_submissions = false;
            }
        }
        Ok(())
    }
    .await;
    #[cfg(not(target_arch = "wasm32"))]
    loop_res?;
    #[cfg(target_arch = "wasm32")]
    if let Err(err) = loop_res {
        drain_unwaited_wasm_prefill_on_abort(
            has_unwaited_prefill_submissions,
            model,
            state.gpu_state.as_deref(),
            waiter,
        )
        .await;
        return Err(err);
    }

    let prerouter_required = model.has_prerouter()
        && state.is_streaming_active()
        && !(state.gpu_state.is_some() && !state.force_cpu && model.expert_store.is_some())
        && !state
            .oracle
            .as_ref()
            .is_some_and(crate::oracle::PrerouterOracle::is_fault_injected);
    if prerouter_required && !state.is_prerouter_staged() {
        return Err(flm_common::Error::InvalidShape(
            "Prerouter predictions were not staged after final prefill token".to_owned(),
        ));
    }

    if !on_progress(total, total) {
        return Err(flm_common::Error::Compute(
            crate::state_machine::adapter::ERR_YIELD_BUDGET_ABORTED.to_owned(),
        ));
    }
    Ok(())
}

/// Number of single-token `wasm32` prefill steps between GPU queue drains and ephemeral
/// uniform/shadow buffer reclamation (preserving warm bind-group caches) so mobile WebGPU drivers
/// (e.g. Dawn/Vulkan on Mali/Adreno) never accumulate gigabytes of unretired command and staging
/// buffers on long/system/tool prompts.
#[cfg(target_arch = "wasm32")]
const WASM_PREFILL_RECLAIM_INTERVAL_TOKENS: usize = 16;

/// Minimal 4-byte (`wgpu::COPY_BUFFER_ALIGNMENT`) `mapAsync` barrier read forcing WebGPU queue retirement.
#[cfg(target_arch = "wasm32")]
const WASM_PREFILL_BARRIER_READ_BYTES: usize = 4;

async fn run_prefill_token_step<W: crate::state_machine::GpuCompletion>(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    output: crate::StepOutput<'_>,
    waiter: &W,
) -> flm_common::Result<()> {
    let mut sm = crate::DecodeStateMachine::new_with_output(model, token, state, output)?;
    while !sm.is_done() {
        match sm.step() {
            crate::DecodeStep::Record(_) => {
                sm.advance_record()?;
            }
            crate::DecodeStep::AwaitRouting(layer) => {
                sm.wait_routing_async(layer, waiter).await?;
            }
            crate::DecodeStep::AwaitToken => {
                sm.wait_token_async(waiter).await?;
            }
            crate::DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
async fn drain_wasm_prefill_queue<W: crate::state_machine::GpuCompletion>(
    model: &Model,
    gpu: &crate::gpu_decode_state::GpuDecodeState,
    waiter: &W,
) -> flm_common::Result<()> {
    let ticket = model
        .context
        .enqueue_read(
            gpu.h_buf.device_buffer().as_ref(),
            0,
            WASM_PREFILL_BARRIER_READ_BYTES,
        )
        .map_err(|err| {
            flm_common::Error::Compute(format!("wasm32 prefill barrier enqueue failed: {err}"))
        })?;
    let barrier = waiter
        .await_readback(model.context.as_ref(), ticket)
        .await?;
    tracing::trace!(
        barrier_bytes = barrier.len(),
        "wasm32 prefill GPU queue barrier retired"
    );
    Ok(())
}

#[cfg(target_arch = "wasm32")]
async fn drain_unwaited_wasm_prefill_on_abort<W: crate::state_machine::GpuCompletion>(
    has_unwaited_prefill_submissions: bool,
    model: &Model,
    gpu_state: Option<&crate::gpu_decode_state::GpuDecodeState>,
    waiter: &W,
) {
    if !has_unwaited_prefill_submissions || model.context.is_lost() {
        return;
    }
    if let Some(gpu) = gpu_state
        && let Err(drain_err) = drain_wasm_prefill_queue(model, gpu, waiter).await
    {
        tracing::warn!(
            error = %drain_err,
            "wasm32 prefill abort/error GPU queue drain failed"
        );
    }
}

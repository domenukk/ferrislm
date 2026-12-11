//! Readback and finalization logic for decode state machine.

use std::sync::Arc;

use crate::{
    decode::helpers::{KernelStage, map_compute_error},
    sampling::{InlineSampler, InlineSamplingPlan},
    state::GpuDecodeState,
    state_machine::{machine::DecodeStateMachine, step::DecodeStep},
};

/// Positions between the history length at record time and the sampled token's position: the
/// input token is appended to `token_history` only after finalization.
const GPU_SAMPLED_TOKEN_POSITION_OFFSET: usize = 1;
/// Logit sentinel assigned to the winning token index in fast GPU argmax mode.
pub const FAST_ARGMAX_SELECTED_LOGIT: f32 = 1.0;
/// Logit sentinel assigned to non-selected token indices in fast GPU argmax mode.
///
/// `-inf` keeps the one-hot buffer a valid distribution concentrated on the GPU-sampled token, so
/// a host sampler that misses the fast-path cache (any temperature, top-k or top-p) can only
/// re-select that token instead of drawing uniformly over the vocabulary.
pub const FAST_ARGMAX_UNSELECTED_LOGIT: f32 = f32::NEG_INFINITY;
/// Sustained numerical overflow threshold on Trap T1 clip guard triggers (`L83.G.2`).
pub const SUSTAINED_OVERFLOW_THRESHOLD: usize = 32;
/// Layer multiplier floor for the per-step overflow threshold, so a layerless model still trips it.
const MIN_OVERFLOW_THRESHOLD_LAYERS: usize = 1;

/// Strongly-typed 4-byte device readback payload for the GPU-sampled winning token ID.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeviceSampledTokenReadback {
    /// Winning token index in little-endian wire order.
    pub token_id_le: u32,
}

/// Strongly-typed 4-byte device readback payload for the Trap T1 clip / NaN guard counter.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeviceNanGuardReadback {
    /// Number of overflow / NaN guard triggers observed during the decode step (little-endian).
    pub fired_count_le: u32,
}

/// Strongly-typed 8-byte `(seed_lo, seed_hi)` pair split from a 64-bit Weyl PRNG seed.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeviceSamplingSeedPair {
    /// Low 32 bits of the step seed (little-endian).
    pub seed_lo_le: u32,
    /// High 32 bits of the step seed (little-endian).
    pub seed_hi_le: u32,
}

/// Host consumer that needs the token's final hidden state copied off the device (`L164.D.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostHiddenConsumer {
    /// No host reader this token; the hidden state stays on the device.
    None,
    /// NaN-poisoning checks or debug introspection validate the hidden state on the host.
    Validation,
    /// `StreamMode::Verify` compares the live hidden state on the host.
    StreamVerify,
    /// Host prerouter heads evaluate the next token's predictions because the device prerouter
    /// stage staged none.
    HostPrerouterHeads,
}

/// Whether host-side validation of the hidden state (NaN poisoning, debug introspection) is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HiddenValidation {
    /// No host validation this token.
    Off,
    /// Poisoning or debug introspection validates the hidden state on the host.
    Requested,
}

/// State of the host prerouter heads at the coming token boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostPrerouterHeads {
    /// The model has no host prerouter heads.
    Absent,
    /// Every expert is resident in `StreamMode::Resident`; no prediction is evaluated.
    AllExpertsResident,
    /// The device prerouter stage already staged next-token predictions.
    DevicePredictionsStaged,
    /// The boundary evaluates the heads on the host from the hidden state.
    NeedHostEvaluation,
}

/// Inputs deciding whether the token's hidden state must be copied to the host (`L164.D.4`).
///
/// Streaming alone and an attached oracle are deliberately absent: host state read after a
/// device sync (`sync_from_device`, tiering, snapshots) is covered by `mark_device_state_dirty`,
/// and an oracle without host heads never reads the hidden state at the token boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HostHiddenSignals {
    validation: HiddenValidation,
    stream_mode: Option<flm_stream::StreamMode>,
    host_heads: HostPrerouterHeads,
}

impl HostHiddenConsumer {
    const fn classify(signals: HostHiddenSignals) -> Self {
        if matches!(signals.validation, HiddenValidation::Requested) {
            return Self::Validation;
        }
        if matches!(signals.stream_mode, Some(flm_stream::StreamMode::Verify)) {
            return Self::StreamVerify;
        }
        match signals.host_heads {
            HostPrerouterHeads::NeedHostEvaluation => Self::HostPrerouterHeads,
            HostPrerouterHeads::Absent
            | HostPrerouterHeads::AllExpertsResident
            | HostPrerouterHeads::DevicePredictionsStaged => Self::None,
        }
    }
}

impl DecodeStateMachine<'_> {
    fn summarize(values: &[f32]) -> (f32, f64, usize) {
        let mut min_val = f32::INFINITY;
        let mut sum_sq = 0.0f64;
        let mut zero_count = 0usize;
        for &v in values {
            if v < min_val {
                min_val = v;
            }
            sum_sq += f64::from(v) * f64::from(v);
            if v == 0.0 {
                zero_count += 1;
            }
        }
        (min_val, sum_sq.sqrt(), zero_count)
    }

    /// Fold one decode step's Trap T1 clip / NaN guard count into the model-wide counter and
    /// fail the step on sustained overflow (`L83.G.2`, `L164.D.1`).
    ///
    /// A step whose count reaches [`SUSTAINED_OVERFLOW_THRESHOLD`] per layer has corrupted the
    /// session's KV / recurrent state, so the state is reset to contain it and the caller is
    /// told through [`flm_common::Error::NumericOverflow`] instead of receiving a token.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NumericOverflow`] on sustained overflow, or the mapped compute
    /// error if the device guard counter cannot be cleared.
    fn apply_clip_guard_fires(
        &mut self,
        gpu: &GpuDecodeState,
        fired: u32,
    ) -> flm_common::Result<()> {
        if fired == 0 {
            return Ok(());
        }
        let fired = usize::try_from(fired).map_err(|err| {
            flm_common::Error::InvalidShape(format!("Trap T1 guard count exceeds usize: {err}"))
        })?;
        tracing::debug!(fired, "Trap T1 clip/NaN guard fire count for this step");
        let total_fired = self
            .model
            .clip_guard_counter
            .fetch_add(fired, std::sync::atomic::Ordering::Relaxed)
            .saturating_add(fired);
        gpu.clip_counter_buf
            .write(&crate::state::CLIP_COUNTER_INIT)
            .map_err(|err| map_compute_error(self.model, &err))?;
        let threshold = SUSTAINED_OVERFLOW_THRESHOLD
            .saturating_mul(self.model.layers.len().max(MIN_OVERFLOW_THRESHOLD_LAYERS));
        if fired < threshold {
            return Ok(());
        }
        self.model
            .clip_guard_counter
            .store(0, std::sync::atomic::Ordering::Relaxed);
        tracing::error!(
            fired,
            total_fired,
            threshold,
            "Sustained numerical overflow detected by Trap T1 clip guard; resetting session state"
        );
        if let Some(coord) = self.state.coordinator_mut() {
            coord.end_token();
        }
        self.state.reset();
        Err(flm_common::Error::NumericOverflow { fired, threshold })
    }
    /// Record GPU repetition-penalty, stochastic top-k/top-p/temperature Gumbel-Max, and final argmax
    /// directly onto `self.cmd_stream` BEFORE `cmd.submit_async` so that single-token decode completes
    /// in a single GPU submission with 1 fence (`L80.D.4`, `L83.A.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU buffer write or kernel dispatch fails.
    pub(crate) fn record_inline_gpu_sampling(
        &mut self,
        gpu: &GpuDecodeState,
    ) -> flm_common::Result<()> {
        let plan = InlineSamplingPlan::for_gpu(gpu)?;
        let rep_penalty = plan.repetition_penalty;

        let history_len = if rep_penalty.is_some() {
            let delta = self.sampling_workspace.fold_history_delta(
                &self.state.token_history,
                self.token.get(),
                self.state.history_epoch,
                self.model.config.vocab_size,
                gpu.history_tokens_buf.len(),
            );
            if let Some(appended) = self
                .sampling_workspace
                .unique_history
                .get(delta.start..delta.total_len)
                && !appended.is_empty()
            {
                gpu.history_tokens_buf
                    .write_at(delta.start, appended)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            delta.total_len
        } else {
            0
        };

        let vocab_size = u32::try_from(self.model.config.vocab_size).map_err(|err| {
            flm_common::Error::InvalidShape(format!("vocab_size overflow: {err}"))
        })?;
        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
            flm_common::Error::Compute(
                "Missing owned CommandStream in record_inline_gpu_sampling".to_owned(),
            )
        })?;
        if let Some(penalty) = rep_penalty
            && history_len > 0
        {
            let num_tokens = u32::try_from(history_len).map_err(|err| {
                flm_common::Error::InvalidShape(format!("history_len overflow: {err}"))
            })?;
            let rep_params = flm_ops::kernels::sampling::RepetitionParams::new(
                num_tokens,
                penalty,
                flm_ops::kernels::sampling::HistoryDedup::Deduplicated,
            );
            let grid = num_tokens.div_ceil(flm_ops::kernels::sampling::SAMPLING_WORKGROUP_SIZE);
            cmd.dispatch_with(
                gpu.kernels.repetition_penalty.as_ref(),
                gpu_compute::Dispatch::linear(grid),
                &[&gpu.out_logits_buf, &gpu.history_tokens_buf],
                bytemuck::bytes_of(&rep_params),
            )
            .map_err(|err| map_compute_error(self.model, &err))?;
            cmd.barrier_compute()
                .map_err(|err| map_compute_error(self.model, &err))?;
        }
        let stochastic = match plan.sampler {
            InlineSampler::DeviceStochastic(device) => Some(device),
            InlineSampler::DeviceArgmax | InlineSampler::HostChain(_) => None,
        };
        let mut two_stage_stochastic = None;
        if let Some(device) = stochastic {
            let sampled_position = self
                .state
                .token_history
                .len()
                .saturating_add(GPU_SAMPLED_TOKEN_POSITION_OFFSET);
            let step_seed = crate::sampling::resolve_step_seed(device.seed, sampled_position);
            let seed_bytes = step_seed.to_le_bytes();
            let seed_pair: DeviceSamplingSeedPair = bytemuck::cast(seed_bytes);
            let params = flm_ops::kernels::sampling::StochasticSampleParams {
                size: vocab_size,
                temperature: device.temperature,
                top_k: device.top_k,
                top_p: device.top_p,
                seed_lo: u32::from_le(seed_pair.seed_lo_le),
                seed_hi: u32::from_le(seed_pair.seed_hi_le),
            };
            two_stage_stochastic =
                flm_ops::kernels::sampling::try_record_stochastic_sample_two_stage(
                    cmd,
                    &gpu.out_logits_buf,
                    &params,
                )?;
            if two_stage_stochastic.is_none() {
                cmd.dispatch_with(
                    gpu.stochastic_sample_kernel.as_ref(),
                    gpu_compute::Dispatch::linear(1),
                    &[&gpu.out_logits_buf],
                    bytemuck::bytes_of(&params),
                )
                .map_err(|err| map_compute_error(self.model, &err))?;
                cmd.barrier_compute()
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
        }
        let random_u = stochastic.map_or(0.0, |device| {
            let sampled_position = self
                .state
                .token_history
                .len()
                .saturating_add(GPU_SAMPLED_TOKEN_POSITION_OFFSET);
            let step_seed = crate::sampling::resolve_step_seed(device.seed, sampled_position)
                ^ (self.state.step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = fast_rands::RomuDuoJrRand::with_seed(step_seed);
            let [b0, b1, b2, ..] = (fast_rands::Rand::next(&mut rng) >> 40).to_le_bytes();
            let u16_lo = u16::from_le_bytes([b0, b1]);
            (f32::from(b2) * 65536.0 + f32::from(u16_lo)) * (1.0 / 16_777_216.0)
        });
        let params_sample = crate::decode::helpers::forward_params(
            gpu,
            &self.state.model_state,
            self.model.hidden_clip,
            None,
            None,
        );
        let (cand_logits, cand_indices, num_candidates): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            u32,
        ) = match two_stage_stochastic.as_ref() {
            Some(out) => (
                &out.candidate_logits,
                &out.candidate_indices,
                out.num_candidates,
            ),
            None => (
                &gpu.out_logits_buf,
                params_sample.weights.zero_index(),
                vocab_size,
            ),
        };
        let sample_params = flm_ops::kernels::sampling::SampleReduceParams {
            num_candidates,
            temperature: stochastic.map_or(0.0, |device| device.temperature),
            random_u,
            ring_slot: 0,
        };
        self.model.record_sample_reduce(
            cmd,
            &params_sample,
            &flm_model::model::record::SampleReduceBindings {
                kernel: gpu.kernels.sample_reduce.as_ref(),
                candidate_logits: cand_logits,
                candidate_indices: cand_indices,
                readback_ring_tokens: &gpu.out_token_id_buf,
                device_token_state: &gpu.device_token_state_buf,
                sample_params: &sample_params,
            },
        )
    }

    fn validate_full_logits(
        &mut self,
        gpu: &GpuDecodeState,
        debug_introspect: bool,
    ) -> flm_common::Result<()> {
        let all_nan_or_neg_inf = {
            let out_logits = self.output.logits_mut().ok_or_else(|| {
                flm_common::Error::InvalidShape(
                    "Missing output logits buffer during non-fast readback".to_owned(),
                )
            })?;
            crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_logits.as_ptr() as usize);
            gpu.last_fast_logits_ptr
                .store(0, std::sync::atomic::Ordering::Relaxed);

            if debug_introspect || tracing::enabled!(tracing::Level::DEBUG) {
                let mut max_val = f32::NEG_INFINITY;
                let mut max_idx = 0u32;
                for (i, &v) in out_logits.iter().enumerate() {
                    if v > max_val {
                        max_val = v;
                        max_idx = u32::try_from(i).map_err(|err| {
                            flm_common::Error::InvalidShape(format!(
                                "Logit index exceeds u32: {err}"
                            ))
                        })?;
                    }
                }
                let (min_val, l2_norm, zero_count) = Self::summarize(out_logits);
                tracing::debug!(
                    max_idx,
                    max_val,
                    min_val,
                    l2_norm,
                    zero_count,
                    len = out_logits.len(),
                    "GPU decode finished read_and_check_logits"
                );
            }

            out_logits
                .iter()
                .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY)
        };

        if all_nan_or_neg_inf {
            self.state.handle_nan_poisoning();
            return Err(flm_common::Error::NanPoisoning(
                "Output logits are all NaN or -infinity after GPU decode step".to_owned(),
            ));
        }
        Ok(())
    }

    fn apply_sampled_token_readback(
        &mut self,
        gpu: &GpuDecodeState,
        gpu_sampled_token: u32,
        fast_readback: bool,
        device_sampled: bool,
    ) -> flm_common::Result<()> {
        if gpu_sampled_token == flm_model::model::GPU_ARGMAX_INVALID_TOKEN {
            self.state.handle_nan_poisoning();
            return Err(flm_common::Error::NanPoisoning(
                "Output logits are all NaN or -infinity after GPU decode step".to_owned(),
            ));
        }

        self.state.last_sampled_token = Some(gpu_sampled_token);

        let out_logits = self.output.logits_mut().ok_or_else(|| {
            flm_common::Error::InvalidShape(
                "Missing output logits buffer after GPU token readback".to_owned(),
            )
        })?;

        let ptr = out_logits.as_ptr() as usize;
        let len = out_logits.len();

        if fast_readback {
            if self.state.step == 0 {
                return Err(flm_common::Error::InvalidShape(
                    "one-hot fast argmax buffer fill is forbidden on step 0".to_owned(),
                ));
            }
            let last_ptr = gpu
                .last_fast_logits_ptr
                .load(std::sync::atomic::Ordering::Relaxed);
            let last_len = gpu
                .last_fast_logits_len
                .load(std::sync::atomic::Ordering::Relaxed);
            let last_idx = gpu
                .last_fast_argmax_idx
                .load(std::sync::atomic::Ordering::Relaxed);

            if last_ptr == ptr && last_len == len {
                let prev_slot = out_logits.get_mut(last_idx).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "Previous fast argmax index {last_idx} out of bounds for logits length {len}"
                    ))
                })?;
                *prev_slot = FAST_ARGMAX_UNSELECTED_LOGIT;
            } else {
                out_logits.fill(FAST_ARGMAX_UNSELECTED_LOGIT);
                gpu.last_fast_logits_ptr
                    .store(ptr, std::sync::atomic::Ordering::Relaxed);
                gpu.last_fast_logits_len
                    .store(len, std::sync::atomic::Ordering::Relaxed);
            }

            let idx = gpu_sampled_token as usize;
            let selected_slot = out_logits.get_mut(idx).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "GPU sampled token ID {gpu_sampled_token} out of bounds for logits buffer length {len}"
                ))
            })?;
            *selected_slot = FAST_ARGMAX_SELECTED_LOGIT;
            gpu.last_fast_argmax_idx
                .store(idx, std::sync::atomic::Ordering::Relaxed);
            crate::sampling::record_fast_gpu_argmax(
                ptr,
                len,
                gpu_sampled_token,
                FAST_ARGMAX_SELECTED_LOGIT.to_bits(),
            );
        } else if device_sampled {
            let selected_logit = out_logits.get(gpu_sampled_token as usize).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "GPU sampled token ID {gpu_sampled_token} out of bounds for logits buffer length {len}"
                ))
            })?;
            crate::sampling::record_fast_gpu_argmax(
                ptr,
                len,
                gpu_sampled_token,
                selected_logit.to_bits(),
            );
        } else {
            crate::sampling::invalidate_fast_gpu_argmax_for_ptr(ptr);
        }
        Ok(())
    }

    fn validate_hidden_state(
        &mut self,
        gpu: &GpuDecodeState,
        hidden_size: usize,
    ) -> flm_common::Result<()> {
        let last_hidden_read = self
            .state
            .model_state
            .last_hidden
            .get(..hidden_size)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("Buffer last_hidden capacity too small".to_owned())
            })?;

        if gpu
            .debug_introspect_logits
            .load(std::sync::atomic::Ordering::Relaxed)
            || tracing::enabled!(tracing::Level::DEBUG)
        {
            let (min_val, l2_norm, zero_count) = Self::summarize(last_hidden_read);
            tracing::debug!(
                min_val,
                l2_norm,
                zero_count,
                len = hidden_size,
                "GPU decode finished read_and_check_hidden"
            );
        }

        let has_nan_hidden = last_hidden_read.iter().any(|&v| v.is_nan());
        let h_slice = self
            .state
            .model_state
            .h
            .get_mut(..hidden_size)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("Buffer h capacity too small".to_owned())
            })?;
        h_slice.copy_from_slice(last_hidden_read);

        if has_nan_hidden {
            self.state.handle_nan_poisoning();
            return Err(flm_common::Error::NanPoisoning(
                "Model state contains NaN after decode step".to_owned(),
            ));
        }
        Ok(())
    }

    /// Classify which host consumer, if any, needs this token's final hidden state (`L164.D.4`).
    fn host_hidden_consumer(&self, debug_introspect: bool) -> HostHiddenConsumer {
        let has_host_heads = self.model.batched_prerouter.is_some()
            || self.model.layers.iter().any(|l| l.prerouter.is_some());
        let host_heads = if !has_host_heads {
            HostPrerouterHeads::Absent
        } else if self.state.is_resident_mode_fully_resident() {
            HostPrerouterHeads::AllExpertsResident
        } else if self.state.has_staged_next_predictions() {
            HostPrerouterHeads::DevicePredictionsStaged
        } else {
            HostPrerouterHeads::NeedHostEvaluation
        };
        HostHiddenConsumer::classify(HostHiddenSignals {
            validation: if flm_model::model::record::is_poisoning_enabled() || debug_introspect {
                HiddenValidation::Requested
            } else {
                HiddenValidation::Off
            },
            stream_mode: self
                .state
                .coordinator()
                .map(flm_stream::PrefetchCoordinator::mode),
            host_heads,
        })
    }

    /// Mirror the host copy of the device hidden state from `last_hidden` into `h`, validating
    /// it for NaNs when poisoning or debug introspection is active.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if a host buffer is shorter than `hidden_size`,
    /// or [`flm_common::Error::NanPoisoning`] if validation finds a NaN.
    fn commit_hidden_readback(
        &mut self,
        gpu: &GpuDecodeState,
        hidden_size: usize,
        debug_introspect: bool,
    ) -> flm_common::Result<()> {
        if flm_model::model::record::is_poisoning_enabled() || debug_introspect {
            return self.validate_hidden_state(gpu, hidden_size);
        }
        let src = self
            .state
            .model_state
            .last_hidden
            .get(..hidden_size)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("Buffer last_hidden capacity too small".to_owned())
            })?;
        let dst = self
            .state
            .model_state
            .h
            .get_mut(..hidden_size)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("Buffer h capacity too small".to_owned())
            })?;
        dst.copy_from_slice(src);
        Ok(())
    }

    pub(super) fn advance_session_after_finalize(&mut self) -> flm_common::Result<()> {
        for layer_state in &mut self.state.model_state.layers {
            match layer_state {
                flm_model::model::LayerState::Mla(cache) => cache.advance(),
                flm_model::model::LayerState::Gqa(cache) => cache.advance(),
                flm_model::model::LayerState::Kda { .. }
                | flm_model::model::LayerState::Mamba2(_)
                | flm_model::model::LayerState::Rwkv7(_) => {}
            }
        }

        if let Some(coord) = self.state.coordinator_mut() {
            coord.end_token();
        }

        if let Some(gpu) = self.gpu.as_ref().map(Arc::clone) {
            let staged_routing = self.staged_routing_bytes.take();
            self.record_device_routed_moe_layers(&gpu, staged_routing.as_deref())?;
            let repaired = self.consume_soft_miss_token_routing_summary(&gpu)?;
            if repaired > 0 {
                tracing::trace!(repaired, "Enqueued soft-miss routing repairs");
            }
        }

        if self.gpu.is_some() {
            self.state.mark_device_state_dirty();
        }

        self.state.step += 1;
        self.state.token_history.push(self.token.get());
        if !self.output.is_prefill_intermediate() {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(gpu) = self.gpu.as_ref().map(Arc::clone) {
                self.harvest_replace_token_outputs(&gpu)?;
            }
            self.state.stage_prerouter_at_token_boundary(self.model);
            if let Some(gpu) = self.gpu.as_ref().map(Arc::clone) {
                self.consume_cascade_lookahead(&gpu)?;
            }
            let prefetched = self
                .state
                .trigger_prerouter_prefetch_all_with_model(self.model)?;
            if prefetched > 0 {
                tracing::trace!(prefetched, "Issued boundary prerouter prefetch tickets");
            }
        } else if let Some(gpu) = self.gpu.as_ref().map(Arc::clone) {
            self.consume_cascade_lookahead(&gpu)?;
        }

        self.step = DecodeStep::Done(self.token);
        Ok(())
    }

    pub(super) fn enqueue_typed_buffer_read<
        T: gpu_compute::layout::ShaderType + Send + Sync + 'static,
    >(
        &self,
        buf: &gpu_compute::TypedBuffer<T>,
        elem_count: usize,
    ) -> flm_common::Result<gpu_compute::ReadbackTicket> {
        let byte_len = elem_count.saturating_mul(size_of::<T>());
        let byte_offset = usize::try_from(buf.offset_bytes()).map_err(|err| {
            flm_common::Error::InvalidShape(format!("TypedBuffer offset overflow: {err}"))
        })?;
        self.model
            .context
            .enqueue_read(buf.device_buffer().as_ref(), byte_offset, byte_len)
            .map_err(|err| map_compute_error(self.model, &err))
    }

    /// Enqueue final token readback (`4 B` sampled token ID, plus staged logits/clip/hidden tickets when required) and return its [`gpu_compute::ReadbackTicket`] (`L67.2.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scheduling the GPU readback or sampling dispatch fails.
    pub fn issue_token_readback(&mut self) -> flm_common::Result<gpu_compute::ReadbackTicket> {
        if self.is_cpu_fallback {
            return Ok(gpu_compute::ReadbackTicket::next());
        }
        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            return Ok(gpu_compute::ReadbackTicket::next());
        };

        self.issue_routing_history_readback(&gpu)?;
        if self.output.is_prefill_intermediate() {
            return self.enqueue_typed_buffer_read(&gpu.out_token_id_buf, 1);
        }

        let debug_introspect = gpu
            .debug_introspect_logits
            .load(std::sync::atomic::Ordering::Relaxed);
        let fast_readback =
            InlineSamplingPlan::for_gpu(&gpu)?.fast_token_readback(self.state.step == 0);

        if !fast_readback {
            let vocab_size = self.model.config.vocab_size;
            let logits_ticket = self.enqueue_typed_buffer_read(&gpu.out_logits_buf, vocab_size)?;
            self.pending_logits_ticket = Some(logits_ticket);
        }

        let need_clip_readback = self.model.hidden_clip.is_some()
            && (cfg!(not(target_arch = "wasm32")) || !fast_readback || debug_introspect);
        if need_clip_readback {
            let clip_ticket = self.enqueue_typed_buffer_read(&gpu.clip_counter_buf, 1)?;
            self.pending_clip_ticket = Some(clip_ticket);
        }

        if self.host_hidden_consumer(debug_introspect) != HostHiddenConsumer::None {
            let hidden_size = self.model.config.hidden_size;
            let hidden_ticket = self.enqueue_typed_buffer_read(&gpu.h_buf, hidden_size)?;
            self.pending_hidden_ticket = Some(hidden_ticket);
        }

        self.enqueue_typed_buffer_read(&gpu.out_token_id_buf, 1)
    }

    /// Enqueue the `[num_layers, top_k]` routing history readback alongside the token's other
    /// readbacks when some `MoE` layer was not read back per layer (`L164.D.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scheduling the readback fails.
    pub(crate) fn issue_routing_history_readback(
        &mut self,
        gpu: &GpuDecodeState,
    ) -> flm_common::Result<()> {
        if self.has_unrecorded_moe_layers()? {
            let ticket =
                self.enqueue_typed_buffer_read(&gpu.moe_topk_idx, gpu.moe_topk_idx.len())?;
            self.pending_routing_ticket = Some(ticket);
        }
        let is_soft_miss = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss);
        if is_soft_miss {
            let summary_words = gpu.token_routing_summary_buf.len();
            let ticket =
                self.enqueue_typed_buffer_read(&gpu.token_routing_summary_buf, summary_words)?;
            self.pending_summary_ticket = Some(ticket);
        }
        if self.cascade_layer0_recorded
            && self.cascade_recorded_mask != 0
            && !self.model.has_prerouter()
            && self.state.coordinator.is_some()
            && !self.state.is_resident_mode_fully_resident()
            && let Some(cascade) = &gpu.residual_gate_cascade
        {
            let ticket = self.enqueue_typed_buffer_read(
                &cascade.out_top_m_early_buf,
                cascade.out_top_m_early_buf.len(),
            )?;
            self.pending_cascade_ticket = Some(ticket);
        }
        Ok(())
    }

    /// Consume final token readback bytes (`&[u8]`, `4 B`), validate logits/hidden state, and advance session state (`L67.2.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if NaNs are detected, or [`flm_common::Error`] if readback validation fails.
    pub fn consume_token_readback(&mut self, bytes: &[u8]) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            self.step = DecodeStep::Done(self.token);
            return Ok(());
        }

        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            self.step = DecodeStep::Done(self.token);
            return Ok(());
        };

        self.flush_pending_unpin();

        if let Some(profiler) = &self.profiler
            && let Some(cmd) = self.cmd_stream.as_ref()
        {
            match cmd.timestamp_results_ms() {
                Ok(results) => {
                    let raw_breakdown = profiler.summarize(&results);
                    let typed_breakdown = KernelStage::from_raw_map(&raw_breakdown);
                    self.state.set_kernel_breakdown(typed_breakdown);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to query GPU timestamp results");
                    self.state.last_kernel_breakdown = None;
                }
            }
        }

        if let Some(ticket) = self.pending_routing_ticket.take() {
            self.staged_routing_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                self.model.context.as_ref(),
                ticket,
            )?);
        }
        if let Some(ticket) = self.pending_summary_ticket.take() {
            self.staged_summary_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                self.model.context.as_ref(),
                ticket,
            )?);
        }
        if let Some(ticket) = self.pending_cascade_ticket.take() {
            self.staged_cascade_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                self.model.context.as_ref(),
                ticket,
            )?);
        }
        if !self.output.is_prefill_intermediate() {
            if let Some(ticket) = self.pending_logits_ticket.take() {
                self.staged_logits_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                    self.model.context.as_ref(),
                    ticket,
                )?);
            }
            if let Some(ticket) = self.pending_clip_ticket.take() {
                self.staged_clip_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                    self.model.context.as_ref(),
                    ticket,
                )?);
            }
            if let Some(ticket) = self.pending_hidden_ticket.take() {
                self.staged_hidden_bytes = Some(crate::decode::helpers::poll_ticket_blocking(
                    self.model.context.as_ref(),
                    ticket,
                )?);
            }

            let debug_introspect = gpu
                .debug_introspect_logits
                .load(std::sync::atomic::Ordering::Relaxed);
            let plan = InlineSamplingPlan::for_gpu(&gpu)?;
            let fast_readback = plan.fast_token_readback(self.state.step == 0);

            if let Some(logits_bytes) = self.staged_logits_bytes.take() {
                {
                    let out_logits = self.output.logits_mut().ok_or_else(|| {
                        flm_common::Error::InvalidShape(
                            "Missing output logits buffer during non-fast readback".to_owned(),
                        )
                    })?;
                    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(out_logits);
                    if logits_bytes.len() != dst_bytes.len() {
                        return Err(flm_common::Error::InvalidShape(format!(
                            "Logits readback byte length mismatch: got {}, expected {}",
                            logits_bytes.len(),
                            dst_bytes.len()
                        )));
                    }
                    dst_bytes.copy_from_slice(&logits_bytes);
                }
                self.validate_full_logits(&gpu, debug_introspect)?;
            }

            let token_bytes = bytes
                .get(..size_of::<DeviceSampledTokenReadback>())
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "Token readback buffer shorter than 4 bytes: {}",
                        bytes.len()
                    ))
                })?;
            let token_readback =
                bytemuck::try_from_bytes::<DeviceSampledTokenReadback>(token_bytes)
                    .copied()
                    .unwrap_or_else(|_err| bytemuck::pod_read_unaligned(token_bytes));
            let gpu_sampled_token = u32::from_le(token_readback.token_id_le);
            self.apply_sampled_token_readback(
                &gpu,
                gpu_sampled_token,
                fast_readback,
                plan.samples_on_device(),
            )?;

            if let Some(clip_bytes) = self.staged_clip_bytes.take() {
                let guard_bytes = clip_bytes
                    .get(..size_of::<DeviceNanGuardReadback>())
                    .ok_or_else(|| {
                        flm_common::Error::InvalidShape(
                            "Clip counter readback shorter than 4B".to_owned(),
                        )
                    })?;
                let guard_readback =
                    bytemuck::try_from_bytes::<DeviceNanGuardReadback>(guard_bytes)
                        .copied()
                        .unwrap_or_else(|_err| bytemuck::pod_read_unaligned(guard_bytes));
                self.apply_clip_guard_fires(&gpu, u32::from_le(guard_readback.fired_count_le))?;
            }

            if let Some(hidden_bytes) = self.staged_hidden_bytes.take() {
                let hidden_size = self.model.config.hidden_size;
                self.state.model_state.ensure_scratch_capacity(hidden_size);
                {
                    let last_hidden_slice = self
                        .state
                        .model_state
                        .last_hidden
                        .get_mut(..hidden_size)
                        .ok_or_else(|| {
                            flm_common::Error::InvalidShape(
                                "Buffer last_hidden capacity too small".to_owned(),
                            )
                        })?;
                    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(last_hidden_slice);
                    if hidden_bytes.len() != dst_bytes.len() {
                        return Err(flm_common::Error::InvalidShape(format!(
                            "Hidden state readback byte length mismatch: got {}, expected {}",
                            hidden_bytes.len(),
                            dst_bytes.len()
                        )));
                    }
                    dst_bytes.copy_from_slice(&hidden_bytes);
                }
                self.commit_hidden_readback(&gpu, hidden_size, debug_introspect)?;
            }
        } else if self.model.hidden_clip.is_some() {
            gpu.clip_counter_buf
                .write(&crate::state::CLIP_COUNTER_INIT)
                .map_err(|err| map_compute_error(self.model, &err))?;
        }

        self.advance_session_after_finalize()
    }

    /// Synchronously finalize the token after `cmd.wait` has completed, reading directly from mapped
    /// unified memory into stack/caller buffers via `TypedBuffer::read_into` (0 `VkBuffer` staging allocations,
    /// 0 second `vkQueueSubmit`s, and 0 `Vec<u8>` heap allocations).
    ///
    /// Falls back to `issue_token_readback` + `poll_ticket_blocking` only if `read_into` is unsupported.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU sampling dispatch or buffer readback fails.
    pub fn finalize_token_sync_direct(&mut self) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            self.step = DecodeStep::Done(self.token);
            return Ok(());
        }
        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            self.step = DecodeStep::Done(self.token);
            return Ok(());
        };

        if self.output.is_prefill_intermediate() {
            if gpu.out_token_id_buf.host_ptr(0).is_none() {
                self.issue_routing_history_readback(&gpu)?;
            }
            return self.consume_token_readback(&[0, 0, 0, 0]);
        }

        self.flush_pending_unpin();

        let debug_introspect = gpu
            .debug_introspect_logits
            .load(std::sync::atomic::Ordering::Relaxed);
        let plan = InlineSamplingPlan::for_gpu(&gpu)?;
        let is_step_zero = self.state.step == 0;
        let fast_readback = plan.fast_token_readback(is_step_zero);

        if gpu.out_token_id_buf.host_ptr(0).is_none()
            && (!fast_readback
                || self.model.hidden_clip.is_some()
                || self.host_hidden_consumer(debug_introspect) != HostHiddenConsumer::None
                || self.has_unrecorded_moe_layers()?)
        {
            return self.finalize_token();
        }

        tracing::trace!(
            step = self.state.step,
            debug_introspect,
            ?plan,
            is_step_zero,
            fast_readback,
            "finalize_token_sync_direct readback plan"
        );

        let mut tok_word = [0u32; 1];
        if gpu.out_token_id_buf.read_into(&mut tok_word).is_err() {
            return self.finalize_token();
        }

        if !fast_readback {
            {
                let out_logits = self.output.logits_mut().ok_or_else(|| {
                    flm_common::Error::InvalidShape(
                        "Missing output logits buffer during non-fast readback".to_owned(),
                    )
                })?;
                if gpu.out_logits_buf.read_into(out_logits).is_err() {
                    return self.finalize_token();
                }
            }
            self.validate_full_logits(&gpu, debug_introspect)?;
        }

        if let Some(profiler) = &self.profiler
            && let Some(cmd) = self.cmd_stream.as_ref()
        {
            match cmd.timestamp_results_ms() {
                Ok(results) => {
                    let raw_breakdown = profiler.summarize(&results);
                    let typed_breakdown = KernelStage::from_raw_map(&raw_breakdown);
                    self.state.set_kernel_breakdown(typed_breakdown);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to query GPU timestamp results");
                    self.state.last_kernel_breakdown = None;
                }
            }
        }

        self.apply_sampled_token_readback(
            &gpu,
            tok_word[0],
            fast_readback,
            plan.samples_on_device(),
        )?;

        if self.model.hidden_clip.is_some() {
            let mut clip_word = [0u32; 1];
            gpu.clip_counter_buf
                .read_into(&mut clip_word)
                .map_err(|err| map_compute_error(self.model, &err))?;
            let [fired] = clip_word;
            self.apply_clip_guard_fires(&gpu, fired)?;
        }

        if self.host_hidden_consumer(debug_introspect) != HostHiddenConsumer::None {
            let hidden_size = self.model.config.hidden_size;
            self.state.model_state.ensure_scratch_capacity(hidden_size);
            let last_hidden_slice = self
                .state
                .model_state
                .last_hidden
                .get_mut(..hidden_size)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape(
                        "Buffer last_hidden capacity too small".to_owned(),
                    )
                })?;
            gpu.h_buf
                .read_into(last_hidden_slice)
                .map_err(|err| map_compute_error(self.model, &err))?;
            self.commit_hidden_readback(&gpu, hidden_size, debug_introspect)?;
        }

        self.advance_session_after_finalize()
    }

    /// Read back output logits, hidden states, and clip counter; advance KV caches and update session state.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::NanPoisoning`] if NaNs are detected, or
    /// [`flm_common::Error`] if buffer readback fails.
    pub fn finalize_token(&mut self) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            self.step = DecodeStep::Done(self.token);
            return Ok(());
        }
        let ticket = self.issue_token_readback()?;
        let bytes =
            crate::decode::helpers::poll_ticket_blocking(self.model.context.as_ref(), ticket)?;
        self.consume_token_readback(&bytes)
    }
}

impl DecodeStateMachine<'_> {
    pub(crate) fn submit_or_rotate_moe_finish_step(
        &mut self,
        is_last: bool,
    ) -> flm_common::Result<()> {
        if let Some((sem_handle, wait_value)) = Self::take_pending_timeline_wait() {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_moe_finish_step".to_owned(),
                )
            })?;
            cmd.submit_async_waiting_on_timeline(sem_handle, wait_value)
                .map_err(|err| map_compute_error(self.model, &err))?;
            Self::set_unretired_timeline_wait(sem_handle, wait_value);
            self.submissions = self.submissions.saturating_add(1);
            if !is_last {
                self.rotate_in_flight_streams()?;
            }
        } else if is_last {
            // Non-last layers keep recording: the next layer's attention and router append to this
            // stream and ship in its routing submission, so the routing wait also retires this
            // finish (one submit and one device round trip per routed layer). Routed slots stay
            // pinned until after that wait, and host writes to the routing buffers all precede it.
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_moe_finish_step".to_owned(),
                )
            })?;
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn finish_routing_step(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: flm_common::LayerIdx,
        remapped: &super::record::RemappedRouting,
    ) -> flm_common::Result<()> {
        let is_last = self.current_layer + 1 >= self.model.layers.len();
        let mapped_slice = remapped
            .mapped_slots
            .get(..remapped.slot_count)
            .unwrap_or(&remapped.mapped_slots);
        self.record_moe_finish_step(gpu, layer_idx, is_last, mapped_slice)?;
        self.current_layer += 1;
        if remapped.expert_count > 0 {
            self.pending_unpin_stack = Some(crate::state::PendingUnpinStack {
                layer: layer_idx,
                experts: remapped.routed_experts,
                count: remapped.expert_count,
            });
        }
        if is_last {
            self.finish_recorded_token(gpu)?;
        } else {
            self.step = DecodeStep::Record(flm_common::LayerIdx::new(self.current_layer));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{HiddenValidation, HostHiddenConsumer, HostHiddenSignals, HostPrerouterHeads};

    const QUIET: HostHiddenSignals = HostHiddenSignals {
        validation: HiddenValidation::Off,
        stream_mode: None,
        host_heads: HostPrerouterHeads::Absent,
    };

    #[test]
    fn streaming_without_host_consumers_keeps_hidden_on_device() {
        for stream_mode in [
            None,
            Some(flm_stream::StreamMode::Resident),
            Some(flm_stream::StreamMode::SoftMiss),
            Some(flm_stream::StreamMode::Replace),
        ] {
            for host_heads in [
                HostPrerouterHeads::Absent,
                HostPrerouterHeads::AllExpertsResident,
                HostPrerouterHeads::DevicePredictionsStaged,
            ] {
                assert_eq!(
                    HostHiddenConsumer::classify(HostHiddenSignals {
                        stream_mode,
                        host_heads,
                        ..QUIET
                    }),
                    HostHiddenConsumer::None,
                    "{stream_mode:?} / {host_heads:?} must not read the hidden state back"
                );
            }
        }
    }

    #[test]
    fn real_host_consumers_read_the_hidden_state_back() {
        let validation = HostHiddenSignals {
            validation: HiddenValidation::Requested,
            ..QUIET
        };
        assert_eq!(
            HostHiddenConsumer::classify(validation),
            HostHiddenConsumer::Validation
        );
        let verify = HostHiddenSignals {
            stream_mode: Some(flm_stream::StreamMode::Verify),
            ..QUIET
        };
        assert_eq!(
            HostHiddenConsumer::classify(verify),
            HostHiddenConsumer::StreamVerify
        );
        let heads = HostHiddenSignals {
            host_heads: HostPrerouterHeads::NeedHostEvaluation,
            ..QUIET
        };
        assert_eq!(
            HostHiddenConsumer::classify(heads),
            HostHiddenConsumer::HostPrerouterHeads
        );
    }
}

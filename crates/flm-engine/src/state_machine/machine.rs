//! Core explicit decode state machine type and lifecycle.

use std::sync::Arc;

use flm_common::{LayerIdx, TokenId};
use flm_model::model::Model;

use crate::{
    decode::helpers::{
        decode_uses_gpu_embed_gather, map_compute_error, prepare_gpu_token_embedding,
        try_ensure_streaming_resources,
    },
    state::{GpuDecodeState, SessionState},
    state_machine::step::{DecodeStep, StepOutput},
};

/// Tokens gathered per single-token decode `embed_gather_4bit` dispatch.
const EMBED_GATHER_DECODE_TOKENS: u32 = 1;
/// `EmbedGatherParams::has_positions` value when no position ids are bound.
const EMBED_GATHER_NO_POSITIONS: u32 = 0;

fn is_cpu_compute_device(model: &Model) -> bool {
    model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some()
}

/// Records the `embed_gather_4bit` dispatch that dequantizes the token embedding row addressed by
/// `gpu.in_token_id_buf` into `gpu.h_buf` (`L100.B.2`).
///
/// Records nothing when decode does not gather the embedding on the device
/// ([`decode_uses_gpu_embed_gather`]); `h_buf` then already holds the row written by
/// [`prepare_gpu_token_embedding`].
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if `hidden_size` or `vocab_size` overflow `u32`, or
/// the mapped compute error if the dispatch cannot be recorded.
pub fn record_gpu_embed_gather(
    model: &Model,
    gpu: &GpuDecodeState,
    cmd: &mut gpu_compute::CommandStream,
) -> flm_common::Result<()> {
    if !decode_uses_gpu_embed_gather(model, gpu) {
        return Ok(());
    }
    let Some(embed_weights) = gpu.weights.word_embeddings() else {
        return Ok(());
    };
    let hidden_dim = u32::try_from(model.config.hidden_size)
        .map_err(|err| flm_common::Error::InvalidShape(format!("hidden_size overflow: {err}")))?;
    let vocab_size = u32::try_from(model.config.vocab_size)
        .map_err(|err| flm_common::Error::InvalidShape(format!("vocab_size overflow: {err}")))?;
    let params = flm_ops::kernels::embed_gather::EmbedGatherParams {
        num_tokens: EMBED_GATHER_DECODE_TOKENS,
        hidden_dim,
        has_positions: EMBED_GATHER_NO_POSITIONS,
        vocab_size,
    };
    let grid_x = hidden_dim.div_ceil(flm_ops::kernels::embed_gather::EMBED_GATHER_WORKGROUP_SIZE);
    match &embed_weights.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
            let kernel = gpu.kernels.embed_gather_4bit_packed_kernel()?;
            cmd.dispatch_with(
                kernel,
                gpu_compute::Dispatch::xy(grid_x, EMBED_GATHER_DECODE_TOKENS),
                &[
                    &gpu.in_token_id_buf,
                    &gpu.in_token_id_buf,
                    embed_weights.w_q.as_ref(),
                    packed_sb.as_ref(),
                    &gpu.h_buf,
                ],
                bytemuck::bytes_of(&params),
            )
            .map_err(|err| map_compute_error(model, &err))?;
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            cmd.dispatch_with(
                gpu.kernels.embed_gather_4bit.as_ref(),
                gpu_compute::Dispatch::xy(grid_x, EMBED_GATHER_DECODE_TOKENS),
                &[
                    &gpu.in_token_id_buf,
                    &gpu.in_token_id_buf,
                    embed_weights.w_q.as_ref(),
                    scales,
                    biases,
                    &gpu.h_buf,
                ],
                bytemuck::bytes_of(&params),
            )
            .map_err(|err| map_compute_error(model, &err))?;
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
            return Err(flm_common::Error::Config(
                "decode embed_gather_4bit does not support MXFP4 scale buffers".to_owned(),
            ));
        }
    }
    cmd.barrier_compute()
        .map_err(|err| map_compute_error(model, &err))
}

/// Explicit state machine executing a single-token decode pass across model layers.
#[derive(Debug)]
pub struct DecodeStateMachine<'a> {
    /// Reference to the active model.
    pub model: &'a Model,
    /// Token ID currently being decoded.
    pub token: TokenId,
    /// Mutable session state.
    pub state: &'a mut SessionState,
    /// Output destination and execution mode (`Logits` vs `PrefillIntermediate`).
    pub output: StepOutput<'a>,
    /// Shared GPU decode state.
    pub gpu: Option<Arc<GpuDecodeState>>,
    /// Current layer index being processed.
    pub current_layer: usize,
    /// Current state machine step.
    pub step: DecodeStep,
    /// Whether execution fell back to CPU reference implementation.
    pub is_cpu_fallback: bool,
    /// Count of per-layer CPU fence waits executed during this token step (`L75.H.1`, `L75.H.3`).
    pub per_layer_waits: u32,
    /// Bitmask of MoE layers that experienced a cold residency miss during this token step (`L75.H.1`).
    pub layer_miss_mask: u32,
    /// Number of GPU submissions issued during this token step (`L75.H.1`).
    pub submissions: u32,
    /// Optional decode profiler accumulating GPU timestamp query spans.
    pub profiler: Option<flm_model::model::profile::DecodeProfiler>,
    /// Pending asynchronous ticket for full vocabulary logits readback.
    pub pending_logits_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Pending asynchronous ticket for clip-guard counter readback.
    pub pending_clip_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Pending asynchronous ticket for hidden state readback.
    pub pending_hidden_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Pending asynchronous ticket for the per-layer `[num_layers, top_k]` routing history
    /// (`moe_topk_idx`) of layers not read back per layer (`L164.D.3`).
    pub pending_routing_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Pending asynchronous ticket for the `832 B` `token_routing_summary_buf` (`L103.B.1`).
    pub pending_summary_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Pending asynchronous ticket for `DeviceResidualGateCascade::out_top_m_early_buf` (`L103.D.1`).
    pub pending_cascade_ticket: Option<gpu_compute::ReadbackTicket>,
    /// Staged bytes for logits readback during async multi-stage finalization.
    pub staged_logits_bytes: Option<Vec<u8>>,
    /// Staged bytes for clip counter readback during async multi-stage finalization.
    pub staged_clip_bytes: Option<Vec<u8>>,
    /// Staged bytes for hidden state readback during async multi-stage finalization.
    pub staged_hidden_bytes: Option<Vec<u8>>,
    /// Staged bytes for the per-layer routing history during async multi-stage finalization.
    pub staged_routing_bytes: Option<Vec<u8>>,
    /// Staged bytes for `token_routing_summary_buf` during async multi-stage finalization.
    pub staged_summary_bytes: Option<Vec<u8>>,
    /// Staged bytes for `DeviceResidualGateCascade::out_top_m_early_buf` during async finalization.
    pub staged_cascade_bytes: Option<Vec<u8>>,
    /// Whether the current layer's shared expert was dispatched asynchronously during expert I/O.
    pub shared_expert_dispatched: bool,
    /// Number of GPU fence waits during this token step (`L80.D.10`).
    pub fences: usize,
    /// Number of device-to-host readbacks during this token step (`L80.D.10`).
    pub readbacks: usize,
    /// Number of device memory allocations during this token step (`L80.D.10`).
    pub device_allocs: usize,
    /// Number of host heap allocations during this token step (`L80.D.10`).
    pub host_allocs: usize,
    /// Exclusively owned primary [`gpu_compute::CommandStream`] for the active decode pass (`L83.A.4`).
    pub cmd_stream: Option<gpu_compute::CommandStream>,
    /// Exclusively owned secondary [`gpu_compute::CommandStream`] for pre-repair overlapped layer dispatches (`L100.C.1`, `L100.C.2`).
    pub cmd_secondary: Option<gpu_compute::CommandStream>,
    /// Number of missing routed experts on current layer for post-repair dispatch (`L100.C.1`).
    pub miss_expert_count: usize,
    /// Number of resident routed experts on current layer dispatched before repair (`L100.C.1`).
    pub resident_expert_count: usize,
    /// Stack-allocated missing expert slots for post-repair dispatch (`L100.C.1`).
    pub miss_slots: [u32; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
    /// Stack-allocated missing expert router weights for post-repair dispatch (`L100.C.1`).
    pub miss_weights: [f32; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
    /// Stack-allocated missing expert router offsets into `0..top_k` for post-repair dispatch (`L100.C.1`).
    pub miss_offsets: [usize; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
    /// Nibble-packed `0..top_k` row permutation for bit-exact two-phase `MoE` combine (`L172.A.3`).
    pub row_perm_nibbles: u64,
    /// Whether the current layer's overlapped two-phase `MoE` uses single-pass ordered combine (`L172.A.3`).
    pub use_ordered_split_combine: bool,
    /// Exclusively owned pre-allocated [`crate::sampling::SamplingWorkspace`] for the active decode pass (`L83.A.4`).
    pub sampling_workspace: crate::sampling::SamplingWorkspace,
    /// `MoE` layers whose routed top-k was recorded during this token step (`L164.D.3`).
    pub routed_layers: crate::state_machine::routing_history::RoutedLayerSet,
    /// Exclusively owned deferred [`crate::decode::helpers::PendingUnpinStack`] for the active decode pass (`L83.A.4`).
    pub pending_unpin_stack: Option<crate::decode::helpers::PendingUnpinStack>,
    /// Whether `cmd_stream` already holds a validated pre-recorded full-GPU pass for `state.step`.
    pub cmd_is_prerecorded: bool,
    /// Per-step multi-layer speculative `StreamMode::Verify` window execution state (`L180.D`).
    pub(crate) active_verify_window:
        Option<crate::state_machine::record::verify_window::ActiveWindowExec>,
    /// True iff the layer-0 dense `ResidualGateCascade` kernel executed during this token (`L188.B`).
    pub(crate) cascade_layer0_recorded: bool,
    /// Bitmask of early layers (`1..=7`) whose cascade lookahead ran during this token (`L188.B`).
    pub(crate) cascade_recorded_mask: u16,
    /// Per-layer speculative suffix cold misses already counted in windowed `Verify` (`L188.A`).
    pub(crate) window_speculative_misses:
        [u8; crate::state_machine::routing_history::MAX_ROUTED_LAYERS],
    /// Whether the current layer's shared expert was dispatched ahead of router readback (`L183.C`).
    pub(crate) router_shared_overlapped: bool,
    /// Whether `StreamMode::Replace` promoted previous-token predicted routing on this step (`L188.C`).
    pub(crate) replace_routing_promoted: bool,
    /// Bitmask of consumer layers executed inline under `StreamMode::Replace` on this step (`L188.C`).
    pub(crate) replace_layers_mask: u64,
    /// Bitmask of prerouter heads recorded in-stream under `StreamMode::Replace` on this step (`L188.C`).
    pub(crate) replace_head_predictions_mask: u64,
    /// Maximum layers recorded per `vkQueueSubmit` on discrete GPUs with `GTT` weight spillover
    /// (`None` when all weights fit in `DEVICE_LOCAL` VRAM or on unified-memory devices).
    pub gtt_max_layers_per_submit: Option<usize>,
    /// Number of layers recorded into `cmd_stream` since the last discrete-`GTT` slice flush.
    pub(crate) gtt_layers_since_submit: usize,
}

impl Drop for DecodeStateMachine<'_> {
    fn drop(&mut self) {
        self.active_verify_window = None;
        if let Some(ref gpu) = self.gpu {
            match gpu.kda_window_snapshot_pool.lock() {
                Ok(mut pool) => pool.disarm(),
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "KDA window snapshot pool poisoned on drop");
                    poisoned.into_inner().disarm();
                }
            }
        }
        if self.gpu.is_some() {
            if let Err(err) = self.drain_in_flight_streams() {
                tracing::debug!(
                    error = %err,
                    "drain_in_flight_streams during DecodeStateMachine drop returned error"
                );
            }
            if let Some(mut stream) = self.cmd_stream.take() {
                if let Err(err) = stream.wait() {
                    tracing::debug!(
                        error = %err,
                        "CommandStream wait during DecodeStateMachine drop returned error"
                    );
                }
                self.state.cmd_primary_owned = Some(stream);
            }
            if let Some(mut stream) = self.cmd_secondary.take() {
                if let Err(err) = stream.wait() {
                    tracing::debug!(
                        error = %err,
                        "CommandStream secondary wait during DecodeStateMachine drop returned error"
                    );
                }
                self.state.cmd_secondary_owned = Some(stream);
            }
            self.state.sampling_workspace_owned = std::mem::take(&mut self.sampling_workspace);
            self.state.pending_unpin_stack_owned = self.pending_unpin_stack.take();
        }
    }
}

impl<'a> DecodeStateMachine<'a> {
    /// Return the [`crate::decode::stage_profile::DecodeStageProfile`] accumulated during this step (`L80.D.10`).
    #[must_use]
    pub const fn stage_profile(&self) -> crate::decode::stage_profile::DecodeStageProfile {
        crate::decode::stage_profile::DecodeStageProfile {
            fences: self.fences,
            readbacks: self.readbacks,
            device_allocs: self.device_allocs,
            host_allocs: self.host_allocs,
        }
    }

    /// Unpin any pending `MoE` layer slots whose GPU execution has completed.
    pub fn flush_pending_unpin(&mut self) {
        crate::decode::helpers::flush_pending_unpin_stack_owned(
            &mut self.pending_unpin_stack,
            self.state,
        );
    }

    /// Construct and initialize a decode state machine for one token with an explicit [`StepOutput`] mode.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::DeviceLost`] if the compute context is lost,
    /// [`flm_common::Error::InvalidShape`] if logits slice length does not match vocabulary size, or
    /// [`flm_common::Error`] if initialization fails.
    pub fn new_with_output(
        model: &'a Model,
        token: u32,
        state: &'a mut SessionState,
        output: StepOutput<'a>,
    ) -> flm_common::Result<Self> {
        if model.context.is_lost() {
            return Err(flm_common::Error::DeviceLost(
                "Vulkan compute device is lost".to_owned(),
            ));
        }

        let vocab_size = model.config.vocab_size;
        if token as usize >= vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "Token ID {token} is out of bounds for vocabulary size {vocab_size}"
            )));
        }

        if let StepOutput::Logits(slice) = &output
            && slice.len() != vocab_size
        {
            return Err(flm_common::Error::InvalidShape(format!(
                "Output logits buffer length ({}) does not match model vocab size ({vocab_size})",
                slice.len()
            )));
        }

        let max_pos = model.config.max_position_embeddings;
        if max_pos > 0 && state.step >= max_pos {
            return Err(flm_common::Error::Tensor(format!(
                "Session step {} reaches or exceeds maximum position embeddings {}",
                state.step, max_pos
            )));
        }

        crate::state_machine::routing_history::RoutedLayerSet::ensure_capacity(model.layers.len())?;

        let token_id = TokenId::new(token);
        let coordinator_was_uninitialized = state.coordinator.is_none();
        try_ensure_streaming_resources(model, state)?;
        state.step_memory_pressure(model)?;

        let is_pure_recurrent = model.has_pure_recurrent_layers();
        let has_runtime_ext = model.has_runtime_extensions();
        let gpu = if state.force_cpu || is_pure_recurrent || has_runtime_ext {
            None
        } else {
            let gpu_arc = match state.ensure_gpu_state(model) {
                Ok(g) => Arc::clone(g),
                Err(err) => {
                    if model.context.is_lost() {
                        return Err(flm_common::Error::DeviceLost(format!(
                            "Device lost during decode state initialization: {err}"
                        )));
                    }
                    return Err(flm_common::Error::Compute(format!(
                        "GPU state unavailable during decode state initialization: {err}"
                    )));
                }
            };
            state.model_state.release_shared_kv_follower_buffers(model);
            Some(gpu_arc)
        };
        if coordinator_was_uninitialized
            && state.coordinator.is_some()
            && let Some(ref g) = gpu
        {
            g.synced_lut_generation
                .store(0, std::sync::atomic::Ordering::Release);
        }

        let profiler = if state.profile_timestamps && model.context.caps().supports_timestamps {
            Some(flm_model::model::profile::DecodeProfiler::new())
        } else {
            None
        };

        let (cmd_stream, cmd_secondary, sampling_workspace, pending_unpin_stack) = if gpu.is_some()
        {
            let stream = state
                .cmd_primary_owned
                .take()
                .unwrap_or_else(|| gpu_compute::CommandStream::new(Arc::clone(&model.context)));
            let stream_sec = state
                .cmd_secondary_owned
                .take()
                .unwrap_or_else(|| gpu_compute::CommandStream::new(Arc::clone(&model.context)));
            let ws = std::mem::take(&mut state.sampling_workspace_owned);
            let unpin = state.pending_unpin_stack_owned.take();
            (Some(stream), Some(stream_sec), ws, unpin)
        } else {
            (
                None,
                None,
                crate::sampling::SamplingWorkspace::default(),
                None,
            )
        };

        let gtt_max_layers_per_submit = gpu.as_ref().and_then(|g| {
            crate::state::resolve_discrete_gtt_max_layers_per_submit(
                model,
                &g.weights,
                state.slot_pool(),
                1,
            )
        });
        Self::reset_timeline_step_waits();
        let mut sm = Self {
            model,
            token: token_id,
            state,
            output,
            gpu,
            current_layer: 0,
            step: DecodeStep::Record(LayerIdx::new(0)),
            is_cpu_fallback: false,
            per_layer_waits: 0,
            layer_miss_mask: 0,
            submissions: 0,
            profiler,
            pending_logits_ticket: None,
            pending_clip_ticket: None,
            pending_hidden_ticket: None,
            pending_routing_ticket: None,
            pending_summary_ticket: None,
            pending_cascade_ticket: None,
            staged_logits_bytes: None,
            staged_clip_bytes: None,
            staged_hidden_bytes: None,
            staged_routing_bytes: None,
            staged_summary_bytes: None,
            staged_cascade_bytes: None,
            shared_expert_dispatched: false,
            cascade_layer0_recorded: false,
            cascade_recorded_mask: 0,
            window_speculative_misses: [0u8;
                crate::state_machine::routing_history::MAX_ROUTED_LAYERS],
            router_shared_overlapped: false,
            replace_routing_promoted: false,
            replace_layers_mask: 0,
            replace_head_predictions_mask: 0,
            gtt_max_layers_per_submit,
            gtt_layers_since_submit: 0,
            fences: 0,
            readbacks: 0,
            device_allocs: 0,
            host_allocs: 0,
            cmd_stream,
            cmd_secondary,
            miss_expert_count: 0,
            resident_expert_count: 0,
            miss_slots: [0u32; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
            miss_weights: [0.0f32; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
            miss_offsets: [0usize; crate::decode::helpers::MAX_STACK_ROUTER_READBACK],
            row_perm_nibbles: 0,
            use_ordered_split_combine: false,
            sampling_workspace,
            routed_layers: crate::state_machine::routing_history::RoutedLayerSet::default(),
            pending_unpin_stack,
            cmd_is_prerecorded: false,
            active_verify_window: None,
        };

        sm.init()?;
        Ok(sm)
    }

    /// Construct and initialize a decode state machine for one token.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::DeviceLost`] if the compute context is lost,
    /// [`flm_common::Error::InvalidShape`] if `out_logits.len != model.config.vocab_size`, or
    /// [`flm_common::Error`] if initialization fails.
    pub fn new(
        model: &'a Model,
        token: u32,
        state: &'a mut SessionState,
        out_logits: &'a mut [f32],
    ) -> flm_common::Result<Self> {
        Self::new_with_output(model, token, state, StepOutput::from_slice(out_logits))
    }

    /// Overrides the discrete-`GTT` per-submission layer cap (`Some(1..num_layers)` to slice
    /// submissions, `None` for single-submit resident execution).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if re-initializing a prerecorded command stream fails.
    pub fn with_gtt_max_layers_per_submit(
        mut self,
        max_layers: Option<usize>,
    ) -> flm_common::Result<Self> {
        self.gtt_max_layers_per_submit =
            max_layers.filter(|&cap| cap > 0 && cap < self.model.layers.len());
        self.gtt_layers_since_submit = 0;
        if self.gtt_max_layers_per_submit.is_some()
            && self.cmd_is_prerecorded
            && let Some(gpu) = self.gpu.as_ref().map(Arc::clone)
        {
            self.cmd_is_prerecorded = false;
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute("Missing owned CommandStream in GTT override".to_owned())
            })?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
            record_gpu_embed_gather(self.model, &gpu, cmd)?;
        }
        Ok(self)
    }

    /// Prefill `tokens` through `StateMachine` routing (`L179.C`).
    ///
    /// Routes `Mamba2` / `Rwkv7` models (`model.has_pure_recurrent_layers()`) to
    /// [`Model::forward_recurrent_gpu`] on GPU and [`Model::step_token`] on CPU, persisting
    /// [`flm_model::model::ModelState`] across subsequent decode steps.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on invalid token/logit bounds, device loss, or compute failure.
    pub fn prefill(
        model: &'a Model,
        tokens: &[u32],
        state: &'a mut SessionState,
        out_logits: &'a mut [f32],
    ) -> flm_common::Result<()> {
        if !model.has_pure_recurrent_layers() && !model.has_runtime_extensions() {
            return crate::prefill::prefill(model, tokens, state, None, out_logits);
        }
        crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_logits.as_ptr() as usize);
        state.last_sampled_token = None;
        if tokens.is_empty() {
            return Ok(());
        }
        if model.context.is_lost() {
            return Err(flm_common::Error::DeviceLost(
                "Vulkan compute device is lost".to_owned(),
            ));
        }
        let vocab_size = model.config.vocab_size;
        if out_logits.len() != vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "Output logits buffer length ({}) does not match model vocab size ({vocab_size})",
                out_logits.len()
            )));
        }
        for &tok in tokens {
            if tok as usize >= vocab_size {
                return Err(flm_common::Error::InvalidShape(format!(
                    "Token ID {tok} is out of bounds for vocabulary size {vocab_size}"
                )));
            }
        }
        let max_pos = model.config.max_position_embeddings;
        let required_seq_len = state.step.saturating_add(tokens.len());
        if max_pos > 0 && required_seq_len > max_pos {
            return Err(flm_common::Error::InvalidShape(format!(
                "Recurrent prefill token sequence length ({required_seq_len}) exceeds max_position_embeddings ({max_pos})"
            )));
        }

        state.token_history.reserve(tokens.len());
        state.step_memory_pressure(model)?;

        if !state.force_cpu && !is_cpu_compute_device(model) && !model.has_runtime_extensions() {
            let kernels = model.ensure_kernels()?;
            model.forward_recurrent_gpu(&kernels, tokens, &mut state.model_state, out_logits)?;
            if out_logits
                .iter()
                .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY)
            {
                state.handle_nan_poisoning();
                return Err(flm_common::Error::NanPoisoning(
                    "NaN detected in logits during GPU recurrent prefill".to_owned(),
                ));
            }
            state.device_state_dirty = crate::state::DeviceSyncState::Dirty;
        } else {
            let last_idx = tokens.len().saturating_sub(1);
            for (idx, &tok) in tokens.iter().enumerate() {
                if idx == last_idx {
                    model.step_token(tok, &mut state.model_state, Some(out_logits))?;
                } else {
                    model.step_token(tok, &mut state.model_state, None)?;
                }
            }
            if out_logits
                .iter()
                .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY)
                || state.model_state.has_nan_after_step(tokens.len())
            {
                state.handle_nan_poisoning();
                return Err(flm_common::Error::NanPoisoning(
                    "NaN detected in logits or model state during CPU recurrent prefill".to_owned(),
                ));
            }
            state.device_state_dirty = crate::state::DeviceSyncState::Clean;
        }

        state.step = required_seq_len;
        state.token_history.extend_from_slice(tokens);
        Ok(())
    }

    fn init(&mut self) -> flm_common::Result<()> {
        if self.model.has_runtime_extensions() {
            self.is_cpu_fallback = true;
            return self.execute_recurrent_cpu();
        }
        if self.model.has_pure_recurrent_layers() {
            if !self.state.force_cpu && !is_cpu_compute_device(self.model) {
                self.is_cpu_fallback = false;
                return self.execute_recurrent_gpu();
            }
            self.is_cpu_fallback = true;
            return self.execute_recurrent_cpu();
        }

        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            self.is_cpu_fallback = true;
            return self.execute_cpu();
        };

        if let Some(residency) = self.state.residency() {
            gpu.sync_residency_lut(residency.device_lut())?;
        }

        if let Err(err) =
            prepare_gpu_token_embedding(self.model, self.token.get(), self.state, &gpu)
        {
            return Err(flm_common::Error::Compute(format!(
                "GPU token embedding failed: {err}"
            )));
        }

        self.state
            .submit_oracle_features_at_token_start(self.model)?;
        let has_per_layer_prerouter = self.model.layers.iter().any(|l| l.prerouter.is_some());
        if (self.state.step <= 1 || !has_per_layer_prerouter)
            && (self.state.is_prerouter_staged() || self.state.oracle.is_some())
        {
            self.state
                .trigger_prerouter_prefetch_all_with_model(self.model)?;
        }
        let prerecorded_meta = self.state.prerecorded_decode_step.take();
        let can_reuse_prerecorded = prerecorded_meta.is_some_and(|(step, len_fp, buf_fp)| {
            let (cur_len_fp, cur_buf_fp) =
                crate::state_machine::record::prerecord_state_fingerprints(
                    &self.state.model_state,
                    &gpu,
                );
            step == self.state.step
                && len_fp == cur_len_fp
                && buf_fp == cur_buf_fp
                && self.model.gemma4_ext.is_none()
                && self.can_prerecord_full_gpu(&gpu)
                && self
                    .cmd_secondary
                    .as_ref()
                    .is_some_and(gpu_compute::CommandStream::is_recording)
        });
        if can_reuse_prerecorded {
            core::mem::swap(&mut self.cmd_stream, &mut self.cmd_secondary);
            self.cmd_is_prerecorded = true;
        } else {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute("Missing owned CommandStream during init".to_owned())
            })?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
            record_gpu_embed_gather(self.model, &gpu, cmd)?;
        }
        if flm_model::model::record::is_poisoning_enabled() {
            gpu.arena
                .fill(flm_model::model::record::SNAN_POISON_PATTERN)
                .map_err(|err| map_compute_error(self.model, &err))?;
        }
        self.step = DecodeStep::Record(LayerIdx::new(0));
        self.current_layer = 0;

        Ok(())
    }

    /// Execute fallback single-token CPU reference decode.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if CPU decode fails.
    pub fn execute_cpu(&mut self) -> flm_common::Result<()> {
        crate::decode::cpu::execute_cpu_decode_with_output(
            self.model,
            self.token.get(),
            self.state,
            &mut self.output,
        )?;
        self.state
            .decode_telemetry
            .update_in_place(flm_stream::DecodeTelemetry {
                step: self.state.step,
                per_layer_waits: 0,
                layer_miss_mask: 0,
                submissions: 0,
            });
        self.state.last_stage_profile = Some(self.stage_profile());
        self.step = DecodeStep::Done(self.token);
        Ok(())
    }

    fn execute_recurrent_gpu(&mut self) -> flm_common::Result<()> {
        let kernels = self.model.ensure_kernels()?;
        let raw_token = self.token.get();
        match &mut self.output {
            StepOutput::Logits(out_logits) => {
                self.model.forward_recurrent_gpu(
                    &kernels,
                    core::slice::from_ref(&raw_token),
                    &mut self.state.model_state,
                    out_logits.as_mut_slice(),
                )?;
                if out_logits
                    .as_slice()
                    .iter()
                    .all(|v| v.is_nan() || *v <= f32::NEG_INFINITY)
                {
                    self.state.handle_nan_poisoning();
                    return Err(flm_common::Error::NanPoisoning(
                        "NaN detected in logits during GPU recurrent decode".to_owned(),
                    ));
                }
            }
            StepOutput::PrefillIntermediate => {
                self.model.step_token_gpu(
                    &kernels,
                    raw_token,
                    &mut self.state.model_state,
                    None,
                )?;
            }
        }
        self.submissions = 1;
        self.readbacks = 1;
        self.state.step = self.state.step.saturating_add(1);
        self.state.token_history.push(raw_token);
        self.state.device_state_dirty = crate::state::DeviceSyncState::Dirty;
        self.state
            .decode_telemetry
            .update_in_place(flm_stream::DecodeTelemetry {
                step: self.state.step,
                per_layer_waits: 0,
                layer_miss_mask: 0,
                submissions: self.submissions,
            });
        self.state.last_stage_profile = Some(self.stage_profile());
        self.step = DecodeStep::Done(self.token);
        Ok(())
    }

    fn execute_recurrent_cpu(&mut self) -> flm_common::Result<()> {
        let raw_token = self.token.get();
        self.model.step_token(
            raw_token,
            &mut self.state.model_state,
            self.output.logits_mut(),
        )?;
        let bad_logits = self
            .output
            .logits()
            .is_some_and(|s| s.iter().all(|v| v.is_nan() || *v <= f32::NEG_INFINITY));
        if bad_logits || self.state.model_state.has_nan_after_step(1) {
            self.state.handle_nan_poisoning();
            return Err(flm_common::Error::NanPoisoning(
                "NaN detected in logits or model state during CPU recurrent step".to_owned(),
            ));
        }
        self.state.step = self.state.step.saturating_add(1);
        self.state.token_history.push(raw_token);
        self.state.device_state_dirty = crate::state::DeviceSyncState::Clean;
        self.state
            .decode_telemetry
            .update_in_place(flm_stream::DecodeTelemetry {
                step: self.state.step,
                per_layer_waits: 0,
                layer_miss_mask: 0,
                submissions: 0,
            });
        self.state.last_stage_profile = Some(self.stage_profile());
        self.step = DecodeStep::Done(self.token);
        Ok(())
    }

    /// Return the current state of the decode state machine.
    #[must_use]
    pub const fn step(&self) -> DecodeStep {
        self.step
    }

    /// Return whether decoding has completed for the token.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        matches!(self.step, DecodeStep::Done(_))
    }

    /// Returns the ordered [`crate::state_machine::step::Stage`] schedule (including
    /// [`crate::state_machine::step::Stage::DeviceHop`] boundaries) for `plan`.
    #[must_use]
    pub fn placement_stages(
        &self,
        plan: &crate::device::DevicePlacementPlan,
    ) -> Vec<crate::state_machine::step::Stage> {
        plan.to_stages(self.model.config.hidden_size, 1)
    }

    /// Returns `Some(Stage::DeviceHop { from, to, bytes })` when transitioning from `from_layer`
    /// to `to_layer` crosses a device boundary under `plan`.
    #[must_use]
    pub fn check_layer_boundary_hop(
        &self,
        plan: &crate::device::DevicePlacementPlan,
        from_layer: usize,
        to_layer: usize,
    ) -> Option<crate::state_machine::step::Stage> {
        let (from, to, bytes) =
            plan.hop_between_layers(from_layer, to_layer, self.model.config.hidden_size, 1)?;
        Some(crate::state_machine::step::Stage::DeviceHop { from, to, bytes })
    }

    /// Synchronizes the active producer stream (if present) and copies `bytes` of the residual
    /// activation buffer from `src_buf` (device `from`) to `dst_buf` (device `to`), returning the
    /// completed [`crate::state_machine::step::Stage::DeviceHop`] stage.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if stream synchronization or buffer transfer fails.
    pub fn execute_device_hop(
        &mut self,
        from: usize,
        to: usize,
        src_buf: &dyn gpu_compute::buffer::DeviceBuffer,
        dst_buf: &dyn gpu_compute::buffer::DeviceBuffer,
        bytes: usize,
    ) -> flm_common::Result<crate::state_machine::step::Stage> {
        if let Some(stream) = self.cmd_stream.as_mut() {
            stream
                .wait()
                .map_err(|err| map_compute_error(self.model, &err))?;
            self.fences = self.fences.saturating_add(1);
            self.per_layer_waits = self.per_layer_waits.saturating_add(1);
        }
        let transferred =
            crate::state_machine::step::execute_device_hop_buffer(src_buf, dst_buf, bytes)?;
        self.readbacks = self.readbacks.saturating_add(1);
        Ok(crate::state_machine::step::Stage::DeviceHop {
            from,
            to,
            bytes: transferred,
        })
    }
}

#[cfg(test)]
mod runtime_ext_dispatch_tests {
    use std::sync::Arc;

    use flm_model::{
        ModelConfig,
        arch::deepseek::{DEFAULT_HC_EPS, DEFAULT_HC_SINKHORN_ITERS, SinkhornMhcSpec},
        loader::make_dummy_model,
        model::{MhcLayerSites, MhcModelExt, MhcSite},
        modules::mhc::{DEFAULT_MHC_RMS_EPS, MhcCollapseMode, MhcLayerSiteWeights},
    };
    use flm_testkit::TinyModelSpec;
    use gpu_compute::{ComputeDevice, DeviceKindHint};

    use super::DecodeStateMachine;
    use crate::state::SessionState;

    #[test]
    fn decode_state_machine_routes_runtime_extensions_on_non_cpu_device_with_exact_parity()
    -> flm_common::Result<()> {
        let mut gpu_caps = flm_ops::CpuDevice::new().caps().clone();
        gpu_caps.kind_hint = DeviceKindHint::DiscreteGpu;
        let gpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::with_caps(gpu_caps));
        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

        let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        let mut spec = cfg.to_spec();
        spec.dims.num_hidden_layers = 1;
        spec.layers.truncate(1);
        spec.mlp_cfgs.truncate(1);
        spec.residency = flm_common::ResidencyPolicy::Resident;
        let tiny_cfg = ModelConfig::from_spec(&spec);

        let hidden = tiny_cfg.hidden_size;
        let n_streams = 4usize;
        let mut b_res = vec![-0.8_f32; n_streams * n_streams];
        for r in 0..n_streams {
            b_res[r * n_streams + r] = 1.0_f32;
        }
        let attn_site = MhcLayerSiteWeights::new_static(
            n_streams,
            hidden,
            vec![0.6, -0.4, 0.2, -0.5],
            vec![1.1, -0.7, 0.3, -0.9],
            b_res.clone(),
            DEFAULT_MHC_RMS_EPS,
        )?;
        let mlp_site = MhcLayerSiteWeights::new_static(
            n_streams,
            hidden,
            vec![-0.3, 0.7, -0.2, 0.5],
            vec![0.9, -0.4, 0.8, -0.6],
            b_res,
            DEFAULT_MHC_RMS_EPS,
        )?;
        let mhc = MhcModelExt {
            spec: SinkhornMhcSpec {
                hc_mult: n_streams,
                sinkhorn_iters: DEFAULT_HC_SINKHORN_ITERS,
                eps: DEFAULT_HC_EPS,
            },
            collapse: MhcCollapseMode::Mean,
            initial_mixer: None,
            layers: vec![MhcLayerSites {
                attn: MhcSite::Sinkhorn(attn_site),
                mlp: MhcSite::Sinkhorn(mlp_site),
            }],
        };

        let gpu_model = make_dummy_model(Arc::clone(&gpu_dev), &tiny_cfg).with_mhc_ext(mhc.clone());
        let cpu_model = make_dummy_model(cpu_dev, &tiny_cfg).with_mhc_ext(mhc);
        assert!(gpu_model.has_runtime_extensions());
        assert_eq!(
            gpu_model.context.caps().kind_hint,
            DeviceKindHint::DiscreteGpu
        );

        let mut session = SessionState::from_model_state(gpu_model.create_state());
        assert!(!session.force_cpu);
        let mut sm_prefill_logits = vec![0.0_f32; tiny_cfg.vocab_size];
        DecodeStateMachine::prefill(&gpu_model, &[1, 2], &mut session, &mut sm_prefill_logits)?;

        let mut sm_decode_logits = vec![0.0_f32; tiny_cfg.vocab_size];
        let sm = DecodeStateMachine::new(&gpu_model, 3, &mut session, &mut sm_decode_logits)?;
        assert!(sm.is_done());
        drop(sm);

        let mut ref_state = cpu_model.create_state();
        let mut ref_prefill_logits = vec![0.0_f32; tiny_cfg.vocab_size];
        cpu_model.forward(&[1, 2], &mut ref_state, &mut ref_prefill_logits)?;
        let mut ref_decode_logits = vec![0.0_f32; tiny_cfg.vocab_size];
        cpu_model.step_token(3, &mut ref_state, Some(&mut ref_decode_logits))?;

        let prefill_diff = sm_prefill_logits
            .iter()
            .zip(&ref_prefill_logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let decode_diff = sm_decode_logits
            .iter()
            .zip(&ref_decode_logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            prefill_diff < 1e-6,
            "prefill parity mismatch: {prefill_diff}"
        );
        assert!(decode_diff < 1e-6, "decode parity mismatch: {decode_diff}");
        Ok(())
    }

    #[test]
    fn decode_state_machine_routes_bonsai_ternary_q2_0_on_non_cpu_device_and_rejects_graph_weights()
    -> flm_common::Result<()> {
        let mut gpu_caps = flm_ops::CpuDevice::new().caps().clone();
        gpu_caps.kind_hint = DeviceKindHint::DiscreteGpu;
        let gpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::with_caps(gpu_caps));
        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

        let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        let mut spec = cfg.to_spec();
        spec.dims.num_hidden_layers = 1;
        spec.layers.truncate(1);
        spec.mlp_cfgs.truncate(1);
        spec.residency = flm_common::ResidencyPolicy::Resident;
        let tiny_cfg = ModelConfig::from_spec(&spec);
        let hidden = tiny_cfg.hidden_size;
        let vocab = tiny_cfg.vocab_size;

        let mut weights = vec![0.0_f32; vocab * hidden];
        for (i, slot) in weights.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -0.25_f32,
                1 => 0.0_f32,
                _ => 0.25_f32,
            };
        }
        let packed_q2 =
            flm_quant::bonsai_ternary::quantize_matrix_q2_0_ternary(&weights, vocab, hidden)?;
        let row_bytes = flm_safetensors::GgufTensorType::Q2_0.byte_len_for_numel(hidden)?;
        let mat = flm_model::modules::linear::BonsaiTernaryMat {
            ggml_type: flm_safetensors::GgufTensorType::Q2_0,
            out_features: vocab,
            in_features: hidden,
            row_bytes,
            byte_len: packed_q2.len(),
            bytes: flm_model::modules::linear::BonsaiRawBytes::Owned(Arc::from(packed_q2)),
            hadamard: None,
            is_inverse: false,
        };
        let bonsai_lm_head = flm_model::QuantLinear::from_repacked_tiles(
            flm_model::modules::linear::RepackedTiles::BonsaiTernary(Box::new(mat)),
        );
        assert!(matches!(
            bonsai_lm_head.repacked_tile_4x8(),
            Some(flm_model::modules::linear::RepackedTiles::BonsaiTernary(_))
        ));

        let mut gpu_model = make_dummy_model(Arc::clone(&gpu_dev), &tiny_cfg);
        gpu_model.lm_head = bonsai_lm_head.clone();
        let mut cpu_model = make_dummy_model(cpu_dev, &tiny_cfg);
        cpu_model.lm_head = bonsai_lm_head;

        assert!(gpu_model.has_bonsai_ternary_weights());
        assert!(gpu_model.has_runtime_extensions());
        assert!(
            flm_model::model::GraphWeights::upload(&gpu_model).is_err(),
            "GraphWeights::upload must fail loudly for BonsaiTernary weights instead of misclassifying as Affine4"
        );

        let mut session = SessionState::from_model_state(gpu_model.create_state());
        let mut sm_prefill = vec![0.0_f32; vocab];
        DecodeStateMachine::prefill(&gpu_model, &[1, 2], &mut session, &mut sm_prefill)?;
        let mut sm_decode = vec![0.0_f32; vocab];
        let sm = DecodeStateMachine::new(&gpu_model, 3, &mut session, &mut sm_decode)?;
        assert!(sm.is_done());
        drop(sm);

        let mut ref_state = cpu_model.create_state();
        let mut ref_prefill = vec![0.0_f32; vocab];
        cpu_model.forward(&[1, 2], &mut ref_state, &mut ref_prefill)?;
        let mut ref_decode = vec![0.0_f32; vocab];
        cpu_model.step_token(3, &mut ref_state, Some(&mut ref_decode))?;

        let prefill_diff = sm_prefill
            .iter()
            .zip(&ref_prefill)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let decode_diff = sm_decode
            .iter()
            .zip(&ref_decode)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(prefill_diff < 1e-6, "Bonsai prefill diff: {prefill_diff}");
        assert!(decode_diff < 1e-6, "Bonsai decode diff: {decode_diff}");

        // Full `Engine` lifecycle (`new` -> `preload_gpu` -> `warmup_model` -> `create_session`
        // -> `prefill` -> `decode_step`) must succeed on a non-CPU device without invoking
        // `GraphWeights::upload` (caught live on `Ternary-Bonsai-2-2B-Q2_0.gguf --backend vulkan`).
        let tok: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(flm_tokenizer::BpeTokenizer::dummy());
        let engine = crate::Engine::new(
            Arc::new(gpu_model),
            tok,
            flm_common::GenerationConfig::default(),
        )?;
        engine.preload_gpu()?;
        crate::warmup::warmup_model(&engine.model)?;
        let mut eng_session = engine.create_session()?;
        let mut eng_prefill = vec![0.0_f32; vocab];
        crate::prefill(
            &engine.model,
            &[1, 2],
            &mut eng_session,
            None,
            &mut eng_prefill,
        )?;
        let mut eng_decode = vec![0.0_f32; vocab];
        crate::decode_step(&engine.model, 3, &mut eng_session, &mut eng_decode)?;
        let eng_diff = eng_decode
            .iter()
            .zip(&ref_decode)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(eng_diff < 1e-6, "Bonsai Engine decode diff: {eng_diff}");
        Ok(())
    }
}

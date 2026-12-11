//! Head-side [`LayerRangePipeline`] driver composing local and remote [`LayerRangeExecutor`]s
//! with GPU-accelerated `lm_head` evaluation and fitted-context enforcement.

use std::sync::{Arc, OnceLock};

use flm_common::{Error, Result};
use flm_model::model::Model;

use super::{
    super::{DevicePlacementPlan, Stage, layer_range_prefill::PipelineHeadCheckpoint},
    GpuLayerRangeResources, LayerRangeExecutor,
};

/// Head-side driver composing [`LayerRangeExecutor`]s according to a [`DevicePlacementPlan`].
///
/// Embedding and the output head run in-process (offloading final `RMSNorm` / `GatedNorm` +
/// `lm_head` + `softcap` to the head GPU whenever available), every [`Stage::LayerRange`] is
/// dispatched to `executors[range.device]` (local or remote), and each [`Stage::DeviceHop`] is
/// realised by the next executor's dispatch.
#[derive(Debug)]
pub struct LayerRangePipeline {
    pub(in crate::device) model: Arc<Model>,
    pub(in crate::device) plan: DevicePlacementPlan,
    pub(in crate::device) executors: Vec<Arc<dyn LayerRangeExecutor>>,
    pub(in crate::device) seq_pos: usize,
    pub(in crate::device) token_history: Vec<u32>,
    pub(in crate::device) session_id: Option<String>,
    pub(in crate::device) topology: flm_config::placement::PipelineTopology,
    pub(in crate::device) force_star_after_ring_rejection: bool,
    pub(in crate::device) mtp_state: Option<flm_model::modules::mtp::NativeMtpState>,
    pub(in crate::device) last_verified_hidden: Vec<f32>,
    pub(in crate::device) last_verified_hidden_pos: Option<usize>,
    pub(in crate::device) mtp_enabled: bool,
    pub(in crate::device) checkpoint_heads:
        std::collections::BTreeMap<u16, (PipelineHeadCheckpoint, u64)>,
    pub(in crate::device) checkpoint_tick: u64,
    pub(in crate::device) gpu_prewake_enabled: bool,
    pub(in crate::device) max_context_override: Option<usize>,
    pub(in crate::device) head_gpu: OnceLock<Option<GpuLayerRangeResources>>,
}

impl LayerRangePipeline {
    /// Builds a pipeline and checks that `plan` is executable over `executors`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the ranges do not tile `0..num_layers` contiguously, a
    /// range names an executor index out of bounds, or an executor cannot serve its range.
    pub fn new(
        model: Arc<Model>,
        plan: DevicePlacementPlan,
        executors: Vec<Arc<dyn LayerRangeExecutor>>,
    ) -> Result<Self> {
        let num_layers = model.layers.len();
        let mut expected_start = 0usize;
        for range in &plan.ranges {
            if range.start != expected_start {
                return Err(Error::Config(format!(
                    "layer range [{}, {}) does not continue at layer {expected_start}",
                    range.start, range.end
                )));
            }
            let Some(executor) = executors.get(range.device) else {
                return Err(Error::Config(format!(
                    "layer range [{}, {}) names executor {} but only {} executors exist",
                    range.start,
                    range.end,
                    range.device,
                    executors.len()
                )));
            };
            let served = executor.served_range();
            if range.start < served.start || range.end > served.end {
                return Err(Error::Config(format!(
                    "executor {} serves [{}, {}) but the plan assigns it [{}, {})",
                    range.device, served.start, served.end, range.start, range.end
                )));
            }
            expected_start = range.end;
        }
        if expected_start != num_layers {
            return Err(Error::Config(format!(
                "layer ranges cover 0..{expected_start} but the model has {num_layers} layers"
            )));
        }
        let mtp_enabled = model.has_mtp();
        let mtp_state = mtp_enabled.then(|| model.new_mtp_state());
        Ok(Self {
            model,
            plan,
            executors,
            seq_pos: 0,
            token_history: Vec::new(),
            session_id: None,
            topology: flm_config::placement::PipelineTopology::Auto,
            force_star_after_ring_rejection: false,
            mtp_state,
            last_verified_hidden: Vec::new(),
            last_verified_hidden_pos: None,
            mtp_enabled,
            checkpoint_heads: std::collections::BTreeMap::new(),
            checkpoint_tick: 0,
            gpu_prewake_enabled: false,
            max_context_override: None,
            head_gpu: OnceLock::new(),
        })
    }

    /// Caps this pipeline's enforced maximum context window to `max_context_tokens` (e.g. fitted
    /// `policy.kv_pages` capacity).
    #[must_use]
    pub const fn with_max_context(mut self, max_context_tokens: usize) -> Self {
        self.max_context_override = if max_context_tokens > 0 {
            Some(max_context_tokens)
        } else {
            None
        };
        self
    }

    /// Returns the effective fitted maximum context length enforced across this pipeline.
    #[must_use]
    pub fn effective_max_context(&self) -> usize {
        let mut cap = self.model.config.max_position_embeddings.max(1);
        if let Some(explicit) = self.max_context_override
            && explicit > 0
        {
            cap = cap.min(explicit);
        }
        for exec in &self.executors {
            if let Some(exec_cap) = exec.fitted_max_context()
                && exec_cap > 0
            {
                cap = cap.min(exec_cap);
            }
        }
        cap
    }

    pub(in crate::device) fn ensure_within_fitted_context(
        &self,
        batch_tokens: usize,
    ) -> Result<()> {
        let max_ctx = self.effective_max_context();
        let end_pos = self.seq_pos.saturating_add(batch_tokens);
        if end_pos > max_ctx {
            return Err(Error::InvalidShape(format!(
                "LayerRangePipeline seq_pos ({}) + batch_tokens ({batch_tokens}) = {end_pos} exceeds fitted max_context ({max_ctx})",
                self.seq_pos
            )));
        }
        Ok(())
    }

    /// Attaches a session ID propagated on every [`super::super::RemoteLayerRangeRequest`] (`L162.C.2`).
    #[must_use]
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Sets or updates the session ID propagated on every [`super::super::RemoteLayerRangeRequest`] (`L162.C.2`).
    pub fn set_session_id(&mut self, session_id: Option<String>) {
        self.session_id = session_id;
    }

    /// Returns the configured session ID, if any (`L162.C.2`).
    #[must_use]
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// The placement plan this pipeline executes.
    #[must_use]
    pub const fn plan(&self) -> &DevicePlacementPlan {
        &self.plan
    }

    /// Sequence position of the next token.
    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.seq_pos
    }

    /// Tokens fed through the pipeline in the current sequence.
    #[must_use]
    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    /// Starts a fresh sequence and notifies local + ring-entry executors to reset session state.
    pub fn begin_sequence(&mut self) {
        self.seq_pos = 0;
        self.token_history.clear();
        self.reset_mtp_tracking();
        if let Err(err) = self.notify_reset_session() {
            tracing::warn!(error = %err, "Failed resetting layer-range stage session on begin_sequence");
        }
    }

    /// Rolls the pipeline sequence position, token history, and active stage sessions back to `seq_pos` (`L162.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `seq_pos > self.seq_pos`, or any executor rollback error.
    pub fn rollback_to(&mut self, seq_pos: usize) -> Result<()> {
        if seq_pos > self.seq_pos {
            return Err(Error::InvalidArgument(format!(
                "cannot rollback pipeline to seq_pos {seq_pos} > current seq_pos {}",
                self.seq_pos
            )));
        }
        let did_shrink = seq_pos < self.seq_pos;
        if did_shrink {
            self.notify_rollback_session(seq_pos)?;
        }
        self.rollback_mtp_tracking(seq_pos)?;
        self.token_history.truncate(seq_pos);
        self.seq_pos = seq_pos;
        Ok(())
    }

    /// Runs `tokens` (`M >= 1`) through embedding, every layer range and the output head,
    /// writing the last position's vocabulary logits into `out_logits`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `tokens` is empty, exceeds fitted context, or
    /// `out_logits.len() != vocab_size`, [`Error::Config`] if a stage names an executor out of
    /// bounds, and any executor error.
    pub fn forward(&mut self, tokens: &[u32], out_logits: &mut [f32]) -> Result<Vec<Stage>> {
        let hidden_size = self.model.config.hidden_size;
        let vocab_size = self.model.config.vocab_size;
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "LayerRangePipeline::forward called with no tokens".to_owned(),
            ));
        }
        if out_logits.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {vocab_size}",
                out_logits.len()
            )));
        }
        let batch_tokens = tokens.len();
        self.ensure_within_fitted_context(batch_tokens)?;
        let start_seq_pos = self.seq_pos;
        if start_seq_pos > 0 {
            self.maybe_prewake_gpu();
        }
        let stages = self.plan.to_stages(hidden_size, batch_tokens);
        let mut hidden = vec![0.0_f32; batch_tokens.saturating_mul(hidden_size)];
        self.execute_with_standby_replay(
            &stages,
            tokens,
            batch_tokens,
            super::super::layer_range_speculative::KdaSnapshotCapture::Disabled,
            &mut hidden,
        )?;
        self.evaluate_head(&hidden, batch_tokens, out_logits)?;
        self.advance_mtp_with_verified_batch(start_seq_pos, tokens, &hidden)?;
        self.seq_pos = self.seq_pos.saturating_add(batch_tokens);
        self.token_history.extend_from_slice(tokens);
        Ok(stages)
    }

    pub(in crate::device) fn executor(
        &self,
        device: usize,
    ) -> Result<&Arc<dyn LayerRangeExecutor>> {
        self.executors.get(device).ok_or_else(|| {
            Error::Config(format!(
                "stage names executor {device} but only {} executors exist",
                self.executors.len()
            ))
        })
    }

    /// Evaluates final `RMSNorm` / `GatedNorm` + `lm_head` + `softcap` on the head GPU if
    /// available (reusing an existing local GPU executor's `GraphWeights`, or lazily initializing
    /// head-only GPU resources on coordinator-only heads).
    pub(in crate::device) fn evaluate_head_gpu_if_available(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        all_steps: bool,
        out_logits: &mut [f32],
    ) -> Result<bool> {
        let model_id = self.model.instance_id();
        for candidate in [self.plan.head_device, self.plan.embed_device] {
            if let Some(exec) = self.executors.get(candidate)
                && exec.evaluate_head_gpu(model_id, hidden, batch_tokens, all_steps, out_logits)?
            {
                return Ok(true);
            }
        }
        for (idx, exec) in self.executors.iter().enumerate() {
            if idx != self.plan.head_device
                && idx != self.plan.embed_device
                && exec.evaluate_head_gpu(model_id, hidden, batch_tokens, all_steps, out_logits)?
            {
                return Ok(true);
            }
        }
        let lazy_head = self.head_gpu.get_or_init(|| {
            match GpuLayerRangeResources::try_new_head_only(&self.model) {
                Ok(res) => res,
                Err(err) => {
                    tracing::debug!(error = %err, "lazy head-only GPU resources unavailable; using CPU head");
                    None
                }
            }
        });
        let Some(gpu_head) = lazy_head.as_ref() else {
            return Ok(false);
        };
        if all_steps {
            gpu_head.evaluate_head_batch_gpu(&self.model, hidden, batch_tokens, out_logits)
        } else {
            let hidden_size = self.model.config.hidden_size;
            let last_start = batch_tokens.saturating_sub(1).saturating_mul(hidden_size);
            let last_hidden = hidden
                .get(last_start..last_start.saturating_add(hidden_size))
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "activation holds {} elements; last position needs {}..{}",
                        hidden.len(),
                        last_start,
                        last_start.saturating_add(hidden_size)
                    ))
                })?;
            gpu_head.evaluate_head_gpu(&self.model, last_hidden, out_logits)
        }
    }

    /// Final `RMSNorm` / `GatedNorm` + `lm_head` (and logit soft-cap) over the last position,
    /// running on GPU when resident and falling back to CPU otherwise.
    pub(in crate::device) fn evaluate_head(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        if self.evaluate_head_gpu_if_available(hidden, batch_tokens, false, out_logits)? {
            return Ok(());
        }
        let hidden_size = self.model.config.hidden_size;
        let last_start = batch_tokens.saturating_sub(1).saturating_mul(hidden_size);
        let last_hidden = hidden
            .get(last_start..last_start.saturating_add(hidden_size))
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "activation holds {} elements; last position needs {}..{}",
                    hidden.len(),
                    last_start,
                    last_start.saturating_add(hidden_size)
                ))
            })?;
        let mut final_normed = vec![0.0_f32; hidden_size];
        self.model.norm.forward(last_hidden, &mut final_normed);
        self.model.project_final_head(&final_normed, out_logits);
        Ok(())
    }
}

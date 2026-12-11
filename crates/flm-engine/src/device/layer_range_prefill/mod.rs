//! Wavefront micro-batch prefill pipelining, bounded worker session LRU, worker health telemetry,
//! and hot-standby replay recovery for [`LayerRangePipeline`] and [`super::LocalLayerRangeExecutor`].

mod wavefront;

use flm_common::{Error, Result};
use flm_config::placement::{DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS, PipelineTopology};
pub use wavefront::{MIN_AUTO_MICROBATCH_TOKENS, auto_tune_prefill_microbatch};

use super::{
    ActivationDType, LayerRange, LayerRangeExecutor, LayerRangePipeline, RingHopSpec, Stage,
    layer_range::{
        CHECKPOINT_DROP_ALL_SLOTS, DEFAULT_GPU_PREWAKE_BUDGET_MS, Gemma4PleSlice,
        INTERNAL_OVERLAP_CHECKPOINT_SLOT, LayerRangeAuxiliaryState,
        MAX_CHECKPOINT_SLOTS_PER_SESSION, Q8_0_WIRE_BLOCK_BYTES, Q8_0_WIRE_BLOCK_ELEMS,
    },
    layer_range_speculative::{KdaSnapshotCapture, RingDispatchPolicy, StageDispatchOptions},
};

pub(super) enum WavefrontSegment {
    Single(LayerRange),
    RingChain {
        first: LayerRange,
        downstream: Vec<RingHopSpec>,
        downstream_devices: Vec<usize>,
        has_standbys: bool,
    },
}

impl WavefrontSegment {
    pub(super) const fn is_ring_chain(&self) -> bool {
        matches!(self, Self::RingChain { .. })
    }

    pub(super) const fn has_standbys(&self) -> bool {
        matches!(
            self,
            Self::RingChain {
                has_standbys: true,
                ..
            }
        )
    }
}

/// Bounded channel capacity between adjacent stages during wavefront prefill pipelining.
pub const WAVEFRONT_STAGE_CHANNEL_BOUND: usize = 2;

/// Maximum consecutive hot-standby prefix replay attempts within a single forward call.
pub const MAX_STANDBY_REPLAY_ATTEMPTS: usize = 4;

/// Canonical error tag emitted when a cold hot-standby replica has been promoted at `seq_pos > 0`
/// and requires the head [`LayerRangePipeline`] to replay `token_history` from `seq_pos = 0`.
pub const STANDBY_REPLAY_REQUIRED_MARKER: &str = "FLM_STANDBY_REPLAY_REQUIRED";

/// Constructs a typed [`Error::Compute`] signaling [`LayerRangePipeline`] to replay its recorded
/// token history from `seq_pos = 0` onto a newly promoted standby worker shard.
#[must_use]
pub fn standby_replay_required_error(detail: impl std::fmt::Display) -> Error {
    Error::Compute(format!("{STANDBY_REPLAY_REQUIRED_MARKER}: {detail}"))
}

/// Returns `true` when `err` requests an automatic pipeline prefix replay onto a promoted standby.
#[must_use]
pub fn is_standby_replay_required(err: &Error) -> bool {
    matches!(err, Error::Compute(msg) if msg.contains(STANDBY_REPLAY_REQUIRED_MARKER))
}

/// Live shard coverage and session capacity telemetry exposed by a layer-range worker.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LayerRangeWorkerInfo {
    /// Inclusive first decoder layer served.
    pub start_layer: usize,
    /// Exclusive end decoder layer served.
    pub end_layer: usize,
    /// Resident active decoder weight footprint in bytes.
    pub active_layer_weight_bytes: u64,
    /// Active resident session state slot count.
    pub active_sessions: usize,
    /// Maximum concurrent session slots retained.
    pub max_sessions: usize,
    /// Whether hardware GPU acceleration is active.
    pub gpu_enabled: bool,
    /// Maximum accepted downstream ring hops (`0` when in-process only).
    pub max_ring_hops: usize,
}

pub(super) struct PrefillMicrobatch {
    pub(super) seq_pos: usize,
    pub(super) batch_tokens: usize,
    pub(super) hidden: Vec<f32>,
    pub(super) tokens: Option<Vec<u32>>,
    pub(super) aux: LayerRangeAuxiliaryState,
    pub(super) kda_snapshots: KdaSnapshotCapture,
}

#[derive(Debug, Clone)]
pub(super) struct PipelineHeadCheckpoint {
    pub(super) seq_pos: usize,
    pub(super) token_history: Vec<u32>,
    pub(super) mtp_state: Option<flm_model::modules::mtp::NativeMtpState>,
    pub(super) last_verified_hidden: Vec<f32>,
    pub(super) last_verified_hidden_pos: Option<usize>,
}

impl LayerRangePipeline {
    /// Reuses the longest common prefix with [`Self::token_history`] and forwards only the suffix (`L162.C.2`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or propagates rollback/forward errors.
    pub fn forward_reusing_prefix(
        &mut self,
        full_prompt_tokens: &[u32],
        out_logits: &mut [f32],
    ) -> Result<(usize, Vec<Stage>)> {
        if full_prompt_tokens.is_empty() {
            return Err(Error::InvalidShape(
                "forward_reusing_prefix called with no tokens".to_owned(),
            ));
        }
        let lcp = self
            .token_history
            .iter()
            .zip(full_prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let reused_len = lcp.min(full_prompt_tokens.len().saturating_sub(1));
        self.rollback_to(reused_len)?;
        let suffix = full_prompt_tokens.get(reused_len..).ok_or_else(|| {
            Error::InvalidShape(format!(
                "reused_len {reused_len} > {}",
                full_prompt_tokens.len()
            ))
        })?;
        Ok((reused_len, self.forward(suffix, out_logits)?))
    }

    /// Evaluates `tokens` under `session_id`, reusing any matching prefix (`L162.C.2`).
    ///
    /// # Errors
    /// Propagates any error from [`Self::forward_reusing_prefix`].
    pub fn forward_for_session(
        &mut self,
        session_id: &str,
        tokens: &[u32],
        out_logits: &mut [f32],
    ) -> Result<Vec<Stage>> {
        if self.session_id.as_deref() != Some(session_id) {
            self.begin_sequence();
            self.session_id = Some(session_id.to_owned());
        }
        Ok(self.forward_reusing_prefix(tokens, out_logits)?.1)
    }

    pub(super) fn collect_wavefront_segments(&self) -> Result<Vec<WavefrontSegment>> {
        let allow_ring = self.ring_chaining_enabled();
        let mut segments = Vec::with_capacity(self.plan.ranges.len());
        let mut idx = 0usize;
        while let Some(&first) = self.plan.ranges.get(idx) {
            let first_exec = self.executor(first.device)?;
            let mut next_idx = idx.saturating_add(1);
            if allow_ring && first_exec.ring_hop_spec(first.start, first.end).is_some() {
                let (mut downstream, mut downstream_devices) = (Vec::new(), Vec::new());
                let mut has_standbys = first_exec.has_standby_replicas();
                while let Some(&next) = self.plan.ranges.get(next_idx) {
                    let next_exec = self.executor(next.device)?;
                    let Some(hop) = next_exec.ring_hop_spec(next.start, next.end) else {
                        break;
                    };
                    has_standbys |= next_exec.has_standby_replicas();
                    downstream.push(hop);
                    downstream_devices.push(next.device);
                    next_idx = next_idx.saturating_add(1);
                }
                if !downstream.is_empty() {
                    segments.push(WavefrontSegment::RingChain {
                        first,
                        downstream,
                        downstream_devices,
                        has_standbys,
                    });
                    idx = next_idx;
                    continue;
                }
            }
            segments.push(WavefrontSegment::Single(first));
            idx = next_idx;
        }
        Ok(segments)
    }

    pub(super) fn partition_control_devices(&self) -> Result<(Vec<usize>, Vec<usize>)> {
        let mut targets = Vec::with_capacity(self.plan.ranges.len());
        let mut downstream = Vec::new();
        for seg in self.collect_wavefront_segments()? {
            let entry = match seg {
                WavefrontSegment::Single(r) => r.device,
                WavefrontSegment::RingChain {
                    first,
                    downstream_devices,
                    ..
                } => {
                    for dev in downstream_devices {
                        if !downstream.contains(&dev) {
                            downstream.push(dev);
                        }
                    }
                    first.device
                }
            };
            if !targets.contains(&entry) {
                targets.push(entry);
            }
        }
        downstream.retain(|dev| !targets.contains(dev));
        Ok((targets, downstream))
    }

    fn for_each_control_target(
        &self,
        mut op: impl FnMut(&dyn LayerRangeExecutor, Option<&str>) -> Result<()>,
    ) -> Result<()> {
        let sid = self.session_id.as_deref();
        let (targets, downstream) = self.partition_control_devices()?;
        for dev in downstream {
            self.executor(dev)?.clear_pending_control(sid);
        }
        for dev in targets {
            op(self.executor(dev)?.as_ref(), sid)?;
        }
        Ok(())
    }

    pub(super) fn notify_rollback_session(&self, seq_pos: usize) -> Result<()> {
        self.for_each_control_target(|exec, sid| exec.rollback_session(sid, seq_pos))
    }
    pub(super) fn notify_reset_session(&self) -> Result<()> {
        self.for_each_control_target(|exec, sid| exec.reset_session(sid))
    }
    pub(super) fn stage_queue_spec_verify(&self) -> Result<()> {
        self.for_each_control_target(|exec, sid| {
            exec.queue_spec_verify(sid);
            Ok(())
        })
    }
    /// Enables or disables opt-in GPU DVFS pre-wake probes before decode and speculative steps.
    pub const fn set_gpu_prewake_enabled(&mut self, enabled: bool) {
        self.gpu_prewake_enabled = enabled;
    }
    /// Returns `true` when opt-in GPU DVFS pre-wake probes are enabled on this pipeline.
    #[must_use]
    pub const fn is_gpu_prewake_enabled(&self) -> bool {
        self.gpu_prewake_enabled
    }
    pub(super) fn maybe_prewake_gpu(&self) {
        if self.gpu_prewake_enabled {
            let woken = self.prewake_gpu_stages(DEFAULT_GPU_PREWAKE_BUDGET_MS);
            tracing::trace!(woken, "dispatched opt-in GPU pre-wake probes");
        }
    }

    /// Snapshots all stage KV/recurrent states and head history into `slot` (`0..u16::MAX - 1`).
    ///
    /// # Errors
    /// Returns [`Error`] if `slot` is reserved or any stage fails to snapshot.
    pub fn save_checkpoint_slot(&mut self, slot: u16) -> Result<()> {
        reject_internal_overlap_slot(slot)?;
        if slot == CHECKPOINT_DROP_ALL_SLOTS {
            return Err(Error::InvalidArgument(
                "slot u16::MAX is reserved for CHECKPOINT_DROP_ALL_SLOTS".to_owned(),
            ));
        }
        self.for_each_control_target(|exec, sid| exec.save_checkpoint_slot(sid, slot))?;
        let head_snap = PipelineHeadCheckpoint {
            seq_pos: self.seq_pos,
            token_history: self.token_history.clone(),
            mtp_state: self.mtp_state.clone(),
            last_verified_hidden: self.last_verified_hidden.clone(),
            last_verified_hidden_pos: self.last_verified_hidden_pos,
        };
        self.checkpoint_tick = self.checkpoint_tick.saturating_add(1);
        let now = self.checkpoint_tick;
        if let Some(existing) = self.checkpoint_heads.get_mut(&slot) {
            *existing = (head_snap, now);
            return Ok(());
        }
        while self.checkpoint_heads.len() >= MAX_CHECKPOINT_SLOTS_PER_SESSION {
            let victim = self
                .checkpoint_heads
                .iter()
                .filter(|&(&id, _)| id != 0)
                .min_by_key(|&(_, (_, ts))| *ts)
                .or_else(|| self.checkpoint_heads.iter().min_by_key(|&(_, (_, ts))| *ts))
                .map(|(&id, _)| id);
            match victim {
                Some(victim_slot) => drop(self.checkpoint_heads.remove(&victim_slot)),
                None => break,
            }
        }
        self.checkpoint_heads.insert(slot, (head_snap, now));
        Ok(())
    }

    /// Restores stage KV/recurrent states and head history from `slot` (`Ok(false)` on miss).
    ///
    /// # Errors
    /// Returns [`Error`] if `slot` is reserved or any worker fails signature/upload validation.
    pub fn load_checkpoint_slot(&mut self, slot: u16) -> Result<bool> {
        reject_internal_overlap_slot(slot)?;
        if slot == CHECKPOINT_DROP_ALL_SLOTS || !self.checkpoint_heads.contains_key(&slot) {
            return Ok(false);
        }
        let mut all_hit = true;
        self.for_each_control_target(|exec, sid| {
            if all_hit && !exec.load_checkpoint_slot(sid, slot)? {
                all_hit = false;
            }
            Ok(())
        })?;
        if !all_hit {
            return Ok(false);
        }
        self.checkpoint_tick = self.checkpoint_tick.saturating_add(1);
        let now = self.checkpoint_tick;
        let Some((saved, ts)) = self.checkpoint_heads.get_mut(&slot) else {
            return Ok(false);
        };
        *ts = now;
        self.seq_pos = saved.seq_pos;
        self.token_history.clone_from(&saved.token_history);
        self.mtp_state.clone_from(&saved.mtp_state);
        self.last_verified_hidden
            .clone_from(&saved.last_verified_hidden);
        self.last_verified_hidden_pos = saved.last_verified_hidden_pos;
        Ok(true)
    }

    /// Drops checkpoint `slot` (or every slot for `CHECKPOINT_DROP_ALL_SLOTS`) across all stages.
    ///
    /// # Errors
    /// Returns [`Error`] if `slot` is reserved or any worker fails to drop the slot.
    pub fn drop_checkpoint_slot(&mut self, slot: u16) -> Result<()> {
        reject_internal_overlap_slot(slot)?;
        self.for_each_control_target(|exec, sid| exec.drop_checkpoint_slot(sid, slot))?;
        if slot == CHECKPOINT_DROP_ALL_SLOTS {
            self.checkpoint_heads.clear();
        } else {
            self.checkpoint_heads.remove(&slot);
        }
        Ok(())
    }

    fn unique_devices(&self) -> Vec<usize> {
        let mut seen = Vec::with_capacity(self.plan.ranges.len());
        for r in &self.plan.ranges {
            if !seen.contains(&r.device) {
                seen.push(r.device);
            }
        }
        seen
    }

    /// Issues an opt-in GPU pre-wake hint (`1..=35` ms) across stages; returns woken count.
    #[must_use]
    pub fn prewake_gpu_stages(&self, budget_ms: u16) -> usize {
        self.unique_devices()
            .into_iter()
            .filter(|&d| {
                self.executors
                    .get(d)
                    .is_some_and(|e| e.prewake_gpu(budget_ms))
            })
            .count()
    }

    /// Returns the latest `(lap_ms, worker_compute_ms)` sample (first ring sample when chaining).
    #[must_use]
    pub fn latest_network_share(&self) -> Option<(f32, f32)> {
        let (mut total_lap, mut total_compute, mut count) = (0.0_f32, 0.0_f32, 0usize);
        let use_ring = self.ring_chaining_enabled();
        for dev in self.unique_devices() {
            if let Some((lap, comp)) = self
                .executors
                .get(dev)
                .and_then(|e| e.latest_network_share())
                && lap.is_finite()
                && lap > 0.0
                && comp.is_finite()
            {
                let clamped = comp.max(0.0).min(lap);
                if use_ring {
                    return Some((lap, clamped));
                }
                total_lap += lap;
                total_compute += clamped;
                count += 1;
            }
        }
        (count > 0 && total_lap > 0.0).then_some((total_lap, total_compute.min(total_lap)))
    }

    /// Number of stages in `self.plan.ranges` backed by remote HTTP ring peers.
    #[must_use]
    pub fn remote_stage_count(&self) -> usize {
        self.plan
            .ranges
            .iter()
            .filter(|r| {
                self.executors
                    .get(r.device)
                    .is_some_and(|ex| ex.ring_hop_spec(r.start, r.end).is_some())
            })
            .count()
    }

    /// Returns `true` when the head [`flm_model::Model`] carries loaded in-model `MTP` modules.
    #[must_use]
    pub fn has_native_mtp(&self) -> bool {
        self.model.has_mtp()
    }
    /// Returns `true` when native in-model `MTP` state tracking and self-drafting are enabled.
    #[must_use]
    pub fn is_mtp_enabled(&self) -> bool {
        self.mtp_enabled && self.model.has_mtp()
    }
    /// Enables or disables native in-model `MTP` teacher-forcing and self-speculative drafting.
    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        let active = enabled && self.model.has_mtp();
        self.mtp_enabled = active;
        if active && self.mtp_state.is_none() {
            self.mtp_state = Some(self.model.new_mtp_state());
        } else if !active {
            self.reset_mtp_tracking();
        }
    }
    /// Builder wrapper over [`Self::set_mtp_enabled`].
    #[must_use]
    pub fn with_mtp_enabled(mut self, enabled: bool) -> Self {
        self.set_mtp_enabled(enabled);
        self
    }
    /// Inspects the pipeline head's current [`flm_model::modules::mtp::NativeMtpState`], if loaded.
    #[must_use]
    pub const fn mtp_state(&self) -> Option<&flm_model::modules::mtp::NativeMtpState> {
        self.mtp_state.as_ref()
    }
    /// Configures the sliced `draftVocab` row limit (`0` = full vocab).
    pub const fn set_mtp_draft_vocab(&mut self, draft_vocab: usize) {
        if let Some(ref mut state) = self.mtp_state {
            state.set_draft_vocab(draft_vocab);
        }
    }
    /// Builder wrapper over [`Self::set_mtp_draft_vocab`].
    #[must_use]
    pub const fn with_mtp_draft_vocab(mut self, draft_vocab: usize) -> Self {
        self.set_mtp_draft_vocab(draft_vocab);
        self
    }
    /// Feeds a newly sampled verified token into the head's `draftVocab` miss-rate EMA once.
    pub fn observe_mtp_verified_token(&mut self, token_id: u32) {
        if let Some(ref mut state) = self.mtp_state {
            state.observe_pending_verified_token(token_id);
        }
    }
    /// Returns the last verified pre-`final_norm` trunk hidden state cached for `MTP` drafting.
    #[must_use]
    pub fn last_verified_hidden(&self) -> &[f32] {
        &self.last_verified_hidden
    }
    /// Single-token decode wrapper over [`Self::forward`].
    ///
    /// # Errors
    /// Propagates any error from [`Self::forward`].
    pub fn forward_step(&mut self, token: u32, out_logits: &mut [f32]) -> Result<Vec<Stage>> {
        self.forward(core::slice::from_ref(&token), out_logits)
    }

    /// Drafts up to `max_draft_tokens` locally via native `MTP` with zero worker network hops.
    ///
    /// # Errors
    /// Returns [`Error`] if `MTP` execution or state rollback fails.
    pub fn draft_native_mtp(
        &mut self,
        last_token: u32,
        max_draft_tokens: usize,
    ) -> Result<Vec<u32>> {
        if !self.is_mtp_enabled() || max_draft_tokens == 0 || self.seq_pos == 0 {
            return Ok(Vec::new());
        }
        let expected_pos = self.seq_pos - 1;
        let hidden_size = self.model.config.hidden_size;
        let Some(ref mut state) = self.mtp_state else {
            return Ok(Vec::new());
        };
        if self.last_verified_hidden_pos != Some(expected_pos)
            || self.last_verified_hidden.len() != hidden_size
            || state.committed_pos() != expected_pos
        {
            return Ok(Vec::new());
        }
        self.model.draft_mtp_tokens(
            last_token,
            &self.last_verified_hidden,
            state,
            max_draft_tokens,
        )
    }

    pub(super) fn reset_mtp_tracking(&mut self) {
        if let Some(ref mut state) = self.mtp_state {
            state.reset();
        }
        self.last_verified_hidden.clear();
        self.last_verified_hidden_pos = None;
    }

    pub(super) fn rollback_mtp_tracking(&mut self, seq_pos: usize) -> Result<()> {
        if seq_pos == 0 {
            self.reset_mtp_tracking();
            return Ok(());
        }
        if let Some(ref mut state) = self.mtp_state {
            state.truncate_to(seq_pos - 1)?;
        }
        if self.last_verified_hidden_pos.is_some_and(|p| p >= seq_pos) {
            self.last_verified_hidden.clear();
            self.last_verified_hidden_pos = None;
        }
        Ok(())
    }

    pub(super) fn advance_mtp_with_verified_batch(
        &mut self,
        start_seq_pos: usize,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<()> {
        if !self.is_mtp_enabled() || tokens.is_empty() {
            return Ok(());
        }
        let hidden_size = self.model.config.hidden_size;
        let expected_elems = tokens.len().saturating_mul(hidden_size);
        if hidden.len() != expected_elems {
            return Err(Error::InvalidShape(format!(
                "MTP verified batch hidden len {} != tokens ({}) * hidden ({hidden_size})",
                hidden.len(),
                tokens.len()
            )));
        }
        let Some(ref mut state) = self.mtp_state else {
            return Ok(());
        };
        if start_seq_pos == 0 {
            self.last_verified_hidden = self
                .model
                .prefill_mtp_teacher_forced(tokens, hidden, state)?;
            self.last_verified_hidden_pos = Some(tokens.len().saturating_sub(1));
            return Ok(());
        }
        let prev_pos = start_seq_pos.saturating_sub(1);
        if self.last_verified_hidden_pos == Some(prev_pos)
            && self.last_verified_hidden.len() == hidden_size
            && state.committed_pos() == prev_pos
        {
            for (idx, &tok) in tokens.iter().enumerate() {
                let h_prev = if idx == 0 {
                    self.last_verified_hidden.as_slice()
                } else if let Some(s) = hidden.get((idx - 1) * hidden_size..idx * hidden_size) {
                    s
                } else {
                    continue;
                };
                self.model.commit_mtp_verified_step(tok, h_prev, state)?;
            }
        }
        let last_off = tokens.len().saturating_sub(1).saturating_mul(hidden_size);
        if let Some(last_slice) = hidden.get(last_off..last_off + hidden_size) {
            self.last_verified_hidden.clear();
            self.last_verified_hidden.extend_from_slice(last_slice);
            self.last_verified_hidden_pos = Some(start_seq_pos + tokens.len() - 1);
        }
        Ok(())
    }

    /// Configures the multi-hop dispatch topology (`Auto` / `Ring` vs `Star`).
    #[must_use]
    pub const fn with_topology(mut self, topology: PipelineTopology) -> Self {
        self.topology = topology;
        self
    }
    /// Enables (`Ring`) or disables (`Star`) peer-to-peer contiguous ring chaining.
    #[must_use]
    pub const fn with_ring_chaining(mut self, enabled: bool) -> Self {
        self.topology = if enabled {
            PipelineTopology::Ring
        } else {
            PipelineTopology::Star
        };
        self
    }
    /// Updates the multi-hop dispatch topology in place.
    pub const fn set_topology(&mut self, topology: PipelineTopology) {
        self.topology = topology;
        self.force_star_after_ring_rejection = false;
    }
    /// Returns the configured [`PipelineTopology`].
    #[must_use]
    pub const fn topology(&self) -> PipelineTopology {
        self.topology
    }
    /// Returns `true` when contiguous remote stages may coalesce into a peer-to-peer ring chain.
    #[must_use]
    pub const fn ring_chaining_enabled(&self) -> bool {
        self.topology.uses_ring_chaining() && !self.force_star_after_ring_rejection
    }

    fn remote_hop_dtypes(&self) -> impl Iterator<Item = ActivationDType> + '_ {
        self.plan.ranges.iter().filter_map(|r| {
            self.executors
                .get(r.device)
                .and_then(|ex| ex.ring_hop_spec(r.start, r.end))
                .map(|hop| hop.dtype)
        })
    }

    fn max_gemma4_aux_wire_bytes_for_batch(
        &self,
        dtype: ActivationDType,
        batch_tokens: usize,
    ) -> usize {
        let Some(ext) = self.model.gemma4_ext.as_deref() else {
            return 0;
        };
        if batch_tokens == 0 {
            return 0;
        }
        let (ple_layers, ple_dim) = match ext.per_layer_embed.as_ref() {
            Some(ple) => (self.model.layers.len(), ple.ple_dim),
            None => (0, 0),
        };
        let mut donor_indices = Vec::new();
        for le in &ext.layers {
            if let Some(src_idx) = le.kv_shared_from
                && !donor_indices.contains(&src_idx)
            {
                donor_indices.push(src_idx);
            }
        }
        let mut donor_kv_elems = Vec::with_capacity(donor_indices.len());
        let spec = self.model.spec();
        for src_idx in donor_indices {
            if let Some(plan) = spec.layers.get(src_idx)
                && let Some(flm_common::spec::AttentionSpec::Gqa(g)) =
                    spec.attn_cfgs.get(plan.attn_cfg.get())
            {
                donor_kv_elems.push(g.kv_heads.get().saturating_mul(g.head_dim));
            }
        }
        super::layer_range::estimate_gemma4_aux_wire_bytes(
            dtype,
            batch_tokens,
            ple_layers,
            ple_dim,
            &donor_kv_elems,
        )
    }

    fn hop_wire_bytes_for_batch(&self, dtype: ActivationDType, batch_tokens: usize) -> usize {
        let elems = batch_tokens.saturating_mul(self.model.config.hidden_size);
        dtype
            .wire_byte_len(elems)
            .saturating_add(self.max_gemma4_aux_wire_bytes_for_batch(dtype, batch_tokens))
    }

    /// Computes the maximum wire payload byte size (activations + worst-case `FLMA` auxiliary
    /// trailer for Gemma-4 `PLE`/donor KV) for `batch_tokens` across all pipeline hops.
    #[must_use]
    pub fn max_wire_bytes_for_batch(&self, batch_tokens: usize) -> usize {
        self.remote_hop_dtypes()
            .map(|dtype| self.hop_wire_bytes_for_batch(dtype, batch_tokens))
            .max()
            .unwrap_or_else(|| self.hop_wire_bytes_for_batch(ActivationDType::F32, batch_tokens))
    }

    /// Returns the maximum micro-batch token count (`>= 1`) whose wire payload (including any
    /// Gemma-4 `FLMA` auxiliary trailer) fits within `max_body_bytes` across every stage of this
    /// pipeline using exact wire dtype sizing.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] when even a single token exceeds `max_body_bytes`.
    pub fn max_tokens_for_body_bytes(&self, max_body_bytes: usize) -> Result<usize> {
        let hidden_size = self.model.config.hidden_size.max(1);
        let single_token_bytes = self.max_wire_bytes_for_batch(1);
        if single_token_bytes > max_body_bytes {
            return Err(Error::InvalidShape(format!(
                "single token payload of {single_token_bytes} bytes exceeds max body bytes {max_body_bytes}"
            )));
        }
        let fit_for_dtype = |dtype: ActivationDType| -> usize {
            let mut hi = max_tokens_for_dtype(dtype, hidden_size, max_body_bytes);
            if self.hop_wire_bytes_for_batch(dtype, hi) <= max_body_bytes {
                return hi.max(1);
            }
            let mut lo = 1_usize;
            while lo < hi {
                let mid = lo.saturating_add(hi.saturating_sub(lo).div_ceil(2));
                if self.hop_wire_bytes_for_batch(dtype, mid) <= max_body_bytes {
                    lo = mid;
                } else {
                    hi = mid.saturating_sub(1);
                }
            }
            lo.max(1)
        };
        let cap = self
            .remote_hop_dtypes()
            .map(fit_for_dtype)
            .min()
            .unwrap_or_else(|| fit_for_dtype(ActivationDType::F32));
        Ok(cap.max(1))
    }

    /// Gathers token embeddings (including Gemma-4 input scaling when present) into `hidden`.
    pub(super) fn embed_tokens_into(&self, tokens: &[u32], hidden: &mut [f32]) -> Result<()> {
        self.model
            .word_embeddings
            .embed_gather(tokens, None, hidden)?;
        if let Some(ext) = self.model.gemma4_ext.as_deref() {
            for val in hidden.iter_mut() {
                *val *= ext.embed_scale;
            }
        }
        Ok(())
    }

    /// Precomputes initial cross-shard auxiliary state (Gemma-4 per-layer `PLE` inputs across
    /// `0..num_layers`) once on the head node so sparse worker shards never need to load `PLE`
    /// embedding tables. Returns empty state for all non-Gemma-4 models.
    pub(super) fn build_initial_aux_state(
        &self,
        tokens: &[u32],
        embedded_hidden: &[f32],
    ) -> Result<LayerRangeAuxiliaryState> {
        let Some(ext) = self.model.gemma4_ext.as_deref() else {
            return Ok(LayerRangeAuxiliaryState::default());
        };
        if ext.per_layer_embed.is_none() {
            return Ok(LayerRangeAuxiliaryState::default());
        }
        let num_tokens = tokens.len();
        let num_layers = self.model.layers.len();
        let mut ple_tok = Vec::new();
        let mut ple_proj = Vec::new();
        let Some(ple_dim) = self.model.prepare_gemma4_ple_batch(
            tokens,
            num_tokens,
            embedded_hidden,
            &mut ple_tok,
            &mut ple_proj,
        )?
        else {
            return Ok(LayerRangeAuxiliaryState::default());
        };
        let expected_elems = num_tokens
            .saturating_mul(num_layers)
            .saturating_mul(ple_dim);
        ple_proj.truncate(expected_elems);
        let slice = Gemma4PleSlice {
            ple_dim,
            batch_tokens: num_tokens,
            start_layer: 0,
            end_layer: num_layers,
            data: ple_proj,
        };
        slice.validate()?;
        Ok(LayerRangeAuxiliaryState {
            donor_kv: Vec::new(),
            ple_slice: Some(slice),
        })
    }

    pub(super) fn embed_microbatch(
        &self,
        seq_pos: usize,
        tokens: &[u32],
    ) -> Result<PrefillMicrobatch> {
        self.embed_microbatch_with_capture(seq_pos, tokens, KdaSnapshotCapture::Disabled)
    }

    pub(super) fn embed_speculative_microbatch(
        &self,
        seq_pos: usize,
        tokens: &[u32],
    ) -> Result<PrefillMicrobatch> {
        self.embed_microbatch_with_capture(seq_pos, tokens, KdaSnapshotCapture::SpeculativeVerify)
    }

    fn embed_microbatch_with_capture(
        &self,
        seq_pos: usize,
        tokens: &[u32],
        kda_snapshots: KdaSnapshotCapture,
    ) -> Result<PrefillMicrobatch> {
        let mut hidden = vec![0.0_f32; tokens.len().saturating_mul(self.model.config.hidden_size)];
        self.embed_tokens_into(tokens, &mut hidden)?;
        let aux = self.build_initial_aux_state(tokens, &hidden)?;
        Ok(PrefillMicrobatch {
            seq_pos,
            batch_tokens: tokens.len(),
            hidden,
            tokens: self.model.gemma4_ext.is_some().then(|| tokens.to_vec()),
            aux,
            kda_snapshots,
        })
    }

    pub(super) fn execute_with_standby_replay(
        &mut self,
        stages: &[Stage],
        tokens: &[u32],
        batch_tokens: usize,
        kda_snapshots: KdaSnapshotCapture,
        hidden: &mut Vec<f32>,
    ) -> Result<()> {
        let hidden_elems = batch_tokens.saturating_mul(self.model.config.hidden_size);
        let dispatch_opts = StageDispatchOptions {
            ring: RingDispatchPolicy::AllowRing,
            kda_snapshots,
        };
        for attempt in 0..=MAX_STANDBY_REPLAY_ATTEMPTS {
            hidden.clear();
            hidden.resize(hidden_elems, 0.0_f32);
            match self.execute_stages_at_seq_pos(
                stages,
                tokens,
                batch_tokens,
                self.seq_pos,
                dispatch_opts,
                hidden,
            ) {
                Ok(ring_rejected) => {
                    self.force_star_after_ring_rejection |= ring_rejected;
                    return Ok(());
                }
                Err(err)
                    if is_standby_replay_required(&err)
                        && self.seq_pos > 0
                        && attempt < MAX_STANDBY_REPLAY_ATTEMPTS =>
                {
                    tracing::warn!(attempt, seq_pos = self.seq_pos, error = %err, "Standby promoted; replaying prefix");
                    self.replay_token_history_from_zero()?;
                }
                Err(err) => return Err(err),
            }
        }
        Err(Error::Compute(format!(
            "exceeded standby replay limit ({MAX_STANDBY_REPLAY_ATTEMPTS})"
        )))
    }

    pub(super) fn replay_token_history_from_zero(&mut self) -> Result<()> {
        if self.token_history.is_empty() {
            return Ok(());
        }
        let hidden_size = self.model.config.hidden_size;
        let chunk_cap = DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS.max(1);
        let history = self.token_history.clone();
        let replay_opts = StageDispatchOptions {
            ring: RingDispatchPolicy::ForceStar,
            kda_snapshots: KdaSnapshotCapture::Disabled,
        };
        for attempt in 0..=MAX_STANDBY_REPLAY_ATTEMPTS {
            let mut cursor = 0usize;
            let mut failed: Option<Error> = None;
            for chunk in history.chunks(chunk_cap) {
                let bt = chunk.len();
                let stages = self.plan.to_stages(hidden_size, bt);
                let mut scratch = vec![0.0_f32; bt.saturating_mul(hidden_size)];
                match self.execute_stages_at_seq_pos(
                    &stages,
                    chunk,
                    bt,
                    cursor,
                    replay_opts,
                    &mut scratch,
                ) {
                    Ok(_) => cursor = cursor.saturating_add(bt),
                    Err(err) => {
                        failed = Some(err);
                        break;
                    }
                }
            }
            match failed {
                None => {
                    self.seq_pos = cursor;
                    return Ok(());
                }
                Some(err)
                    if is_standby_replay_required(&err)
                        && attempt < MAX_STANDBY_REPLAY_ATTEMPTS =>
                {
                    tracing::warn!(attempt, error = %err, "Secondary standby promoted during replay");
                }
                Some(err) => return Err(err),
            }
        }
        Err(Error::Compute(format!(
            "exceeded standby replay limit ({MAX_STANDBY_REPLAY_ATTEMPTS})"
        )))
    }
}

fn reject_internal_overlap_slot(slot: u16) -> Result<()> {
    if slot == INTERNAL_OVERLAP_CHECKPOINT_SLOT {
        return Err(Error::InvalidArgument(
            "slot u16::MAX - 1 is reserved for INTERNAL_OVERLAP_CHECKPOINT_SLOT".to_owned(),
        ));
    }
    Ok(())
}

#[must_use]
fn max_tokens_for_dtype(
    dtype: ActivationDType,
    hidden_size: usize,
    max_body_bytes: usize,
) -> usize {
    let hidden = hidden_size.max(1);
    let mut est = match dtype {
        ActivationDType::F32 | ActivationDType::Bf16 | ActivationDType::F16 => {
            max_body_bytes.div_euclid(dtype.wire_byte_len(hidden).max(1))
        }
        ActivationDType::Q8_0 => {
            let blks = max_body_bytes.div_euclid(Q8_0_WIRE_BLOCK_BYTES);
            let tail = max_body_bytes
                .rem_euclid(Q8_0_WIRE_BLOCK_BYTES)
                .saturating_sub(size_of::<u16>());
            blks.saturating_mul(Q8_0_WIRE_BLOCK_ELEMS)
                .saturating_add(tail)
                .div_euclid(hidden)
        }
    };
    while est > 1 && dtype.wire_byte_len(est.saturating_mul(hidden)) > max_body_bytes {
        est = est.saturating_sub(1);
    }
    est.max(1)
}

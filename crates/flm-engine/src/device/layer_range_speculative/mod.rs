//! Batched speculative draft-verify (`M = K + 1`) over [`LayerRangePipeline`] (`L162.C.3`).
//!
//! Instead of issuing `K + 1` sequential HTTP RPCs per remote layer-range boundary during decode,
//! [`LayerRangePipeline::verify_speculative_draft_batch`] packs `[last_token, draft_0, ..., draft_{K-1}]`
//! into a single `batch_tokens = K + 1` forward pass across all [`crate::device::LayerRangeExecutor`] stages,
//! evaluates `final_norm` + `lm_head` over every row `0..M` via
//! [`LayerRangePipeline::forward_multi_step_logits`], verifies each draft token greedily against
//! the target logits, and on the first mismatch at index `i` rolls the pipeline back in place to
//! `start_seq_pos + 1 + i` via [`LayerRangePipeline::rollback_to`].

mod cpu_layers;

pub(in crate::device) use cpu_layers::forward_gemma4_layer_range_with_aux;
pub use cpu_layers::forward_single_layer_tokens_with_kda_snapshots;
use flm_common::{Error, Result, sampling::SamplingOptions};

use super::{
    LayerRangePipeline, RemoteLayerRangeRequest, Stage, layer_range::LayerRangeAuxiliaryState,
    layer_range_prefill::WavefrontSegment,
};
use crate::{sampling::SamplingWorkspace, speculative::tree_verifier::argmax_logits};

/// Reserved internal worker checkpoint slot (`65_534`) used exclusively for 2-lap speculative overlap.
pub const INTERNAL_OVERLAP_CHECKPOINT_SLOT: u16 = u16::MAX - 1;
/// Backwards-compatible alias for [`INTERNAL_OVERLAP_CHECKPOINT_SLOT`].
pub const OVERLAP_CHECKPOINT_SLOT: u16 = INTERNAL_OVERLAP_CHECKPOINT_SLOT;

/// Controls whether contiguous remote stages may coalesce into a peer-to-peer ring chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(in crate::device) enum RingDispatchPolicy {
    #[default]
    AllowRing,
    ForceStar,
}

/// Controls whether GPU shards capture per-token KDA rollback snapshots for speculative verify.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(in crate::device) enum KdaSnapshotCapture {
    #[default]
    Disabled,
    SpeculativeVerify,
}

impl KdaSnapshotCapture {
    pub(in crate::device) const fn is_enabled(self) -> bool {
        matches!(self, Self::SpeculativeVerify)
    }
}

/// Dispatch options for [`LayerRangePipeline::execute_stages_at_seq_pos`].
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::device) struct StageDispatchOptions {
    pub(in crate::device) ring: RingDispatchPolicy,
    pub(in crate::device) kda_snapshots: KdaSnapshotCapture,
}

/// Outcome of an overlapped 2-window (`w0` + `w1`) speculative verification cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlappedVerifyOutcome {
    /// Verification result for primary window `w0` (`[d_1..d_K]` + bonus/correction token).
    pub first: SpeculativePipelineVerifyResult,
    /// Verification result for overlapped continuation `w1[1..]` (`[d_{K+2}..d_{2K}]` + `b2`)
    /// when `w0` accepted all `K` drafts and its bonus token matched `w1[0] == d_{K+1}`.
    pub second: Option<SpeculativePipelineVerifyResult>,
    /// `true` when the concurrently executed `w1` ring forward matched `w0`'s causal boundary.
    pub overlap_hit: bool,
}

/// Outcome of a single batched (`M = K + 1`) speculative draft-verify pass over a
/// [`LayerRangePipeline`] (`L162.C.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativePipelineVerifyResult {
    /// Accepted tokens in order (`1..=K+1` tokens: any accepted draft tokens followed by the
    /// bonus/resampled target token at the first mismatch or after the last draft token).
    pub accepted_tokens: Vec<u32>,
    /// Number of draft tokens (`0..=K`) that matched the target model's greedy verification.
    pub draft_accepted_count: usize,
    /// Final `seq_pos` of the pipeline after rolling back any rejected suffix (note: the final
    /// bonus/resampled token has been emitted, and `target_logits_out` holds the logits needed or
    /// the pipeline is positioned at `seq_pos` ready for the next step).
    pub committed_seq_pos: usize,
    /// Stages executed during the single batched `M = K + 1` forward pass.
    pub stages: Vec<Stage>,
}

/// Hidden states of the first and second overlapped micro-batches, plus whether the local
/// internal overlap checkpoint slots were saved during dispatch.
type RingOverlapPair = (Vec<f32>, Vec<f32>, bool);

impl LayerRangePipeline {
    /// Runs `tokens` (`M = tokens.len() >= 1`) through embedding, every layer range once with
    /// `batch_tokens = M`, and the output head (`final_norm` + `lm_head`) for **every** token row
    /// `t in 0..M`, writing row `t`'s vocabulary logits into
    /// `&mut all_step_logits_out[t * vocab_size .. (t + 1) * vocab_size]` (`L162.C.3`).
    ///
    /// Advances [`Self::seq_pos`] by `M` and appends `tokens` to [`Self::token_history`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `tokens` is empty or
    /// `all_step_logits_out.len() != tokens.len() * vocab_size`, [`Error::Config`] if a stage
    /// names an executor out of bounds, and any executor error.
    pub fn forward_multi_step_logits(
        &mut self,
        tokens: &[u32],
        all_step_logits_out: &mut [f32],
    ) -> Result<Vec<Stage>> {
        let start_seq_pos = self.seq_pos;
        let (stages, hidden) =
            self.forward_multi_step_logits_and_hidden(tokens, all_step_logits_out)?;
        self.advance_mtp_with_verified_batch(start_seq_pos, tokens, &hidden)?;
        Ok(stages)
    }

    fn forward_multi_step_logits_and_hidden(
        &mut self,
        tokens: &[u32],
        all_step_logits_out: &mut [f32],
    ) -> Result<(Vec<Stage>, Vec<f32>)> {
        let hidden_size = self.model.config.hidden_size;
        let vocab_size = self.model.config.vocab_size;
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "LayerRangePipeline::forward_multi_step_logits called with no tokens".to_owned(),
            ));
        }
        let batch_tokens = tokens.len();
        self.ensure_within_fitted_context(batch_tokens)?;
        let expected_logits_len = batch_tokens.saturating_mul(vocab_size);
        if all_step_logits_out.len() != expected_logits_len {
            return Err(Error::InvalidShape(format!(
                "all_step_logits_out holds {} elements but batch_tokens ({batch_tokens}) * vocab_size ({vocab_size}) = {expected_logits_len}",
                all_step_logits_out.len()
            )));
        }
        let stages = self.plan.to_stages(hidden_size, batch_tokens);
        let mut hidden = vec![0.0_f32; batch_tokens.saturating_mul(hidden_size)];
        let kda_snapshots = if batch_tokens > 1 {
            KdaSnapshotCapture::SpeculativeVerify
        } else {
            KdaSnapshotCapture::Disabled
        };
        self.execute_with_standby_replay(
            &stages,
            tokens,
            batch_tokens,
            kda_snapshots,
            &mut hidden,
        )?;
        self.evaluate_head_all_steps(&hidden, batch_tokens, all_step_logits_out)?;
        self.seq_pos = self.seq_pos.saturating_add(batch_tokens);
        self.token_history.extend_from_slice(tokens);
        Ok((stages, hidden))
    }

    fn commit_mtp_verified_prefix(
        &mut self,
        start_seq_pos: usize,
        batch: &[u32],
        hidden: &[f32],
        committed_len: usize,
    ) -> Result<()> {
        if !self.is_mtp_enabled() || committed_len == 0 {
            return Ok(());
        }
        let hidden_size = self.model.config.hidden_size;
        let h_elems = committed_len.saturating_mul(hidden_size);
        if let (Some(tok_prefix), Some(h_prefix)) =
            (batch.get(..committed_len), hidden.get(..h_elems))
        {
            self.advance_mtp_with_verified_batch(start_seq_pos, tok_prefix, h_prefix)?;
        }
        Ok(())
    }

    /// Executes `Embed`, `DeviceHop`, and `LayerRange` stages at `seq_pos`, coalescing contiguous
    /// remote `LayerRange` hops into a single peer-to-peer ring chain when ring chaining is active
    /// and `!force_star`, and validates the `Head` stage device (`L162.F.2`).
    ///
    /// Returns `Ok(true)` if a replicated ring chain hit a peer-allowlist rejection and seamlessly
    /// fell back to per-stage dispatch so future steps can skip the rejected ring attempt.
    pub(super) fn execute_stages_at_seq_pos(
        &self,
        stages: &[Stage],
        tokens: &[u32],
        batch_tokens: usize,
        seq_pos: usize,
        opts: StageDispatchOptions,
        hidden: &mut Vec<f32>,
    ) -> Result<bool> {
        let hidden_size = self.model.config.hidden_size;
        let include_tokens = self.model.gemma4_ext.is_some();
        let allow_ring =
            matches!(opts.ring, RingDispatchPolicy::AllowRing) && self.ring_chaining_enabled();
        let capture_speculative_snapshots = opts.kda_snapshots.is_enabled();
        let mut aux = LayerRangeAuxiliaryState::default();
        let mut saw_ring_allowlist_rejection = false;
        let mut idx = 0usize;
        while idx < stages.len() {
            let Some(&stage) = stages.get(idx) else {
                break;
            };
            match stage {
                Stage::Embed { device } => {
                    self.executor(device)?;
                    self.embed_tokens_into(tokens, hidden)?;
                    aux = self.build_initial_aux_state(tokens, hidden)?;
                    idx = idx.saturating_add(1);
                }
                Stage::DeviceHop { from, to, bytes } => {
                    self.executor(from)?;
                    self.executor(to)?;
                    let host_bytes = hidden.len().saturating_mul(size_of::<f32>());
                    if bytes != host_bytes {
                        return Err(Error::InvalidShape(format!(
                            "DeviceHop {from}->{to} plans {bytes} bytes but the activation holds {host_bytes}"
                        )));
                    }
                    idx = idx.saturating_add(1);
                }
                Stage::LayerRange { start, end, device } => {
                    let first_exec = self.executor(device)?;
                    let mut downstream_hops = Vec::new();
                    let mut chain_stages = vec![(start, end, device)];
                    let mut chain_has_standbys = first_exec.has_standby_replicas();
                    let mut next_idx = idx.saturating_add(1);
                    if allow_ring && first_exec.ring_hop_spec(start, end).is_some() {
                        while next_idx < stages.len() {
                            let (hop_check, range_idx) = match stages.get(next_idx) {
                                Some(&Stage::DeviceHop { from, to, bytes }) => {
                                    (Some((from, to, bytes)), next_idx.saturating_add(1))
                                }
                                _ => (None, next_idx),
                            };
                            let Some(&Stage::LayerRange {
                                start: next_start,
                                end: next_end,
                                device: next_device,
                            }) = stages.get(range_idx)
                            else {
                                break;
                            };
                            let next_exec = self.executor(next_device)?;
                            let Some(hop_spec) = next_exec.ring_hop_spec(next_start, next_end)
                            else {
                                break;
                            };
                            if let Some((from, to, bytes)) = hop_check {
                                self.executor(from)?;
                                self.executor(to)?;
                                let host_bytes = hidden.len().saturating_mul(size_of::<f32>());
                                if bytes != host_bytes {
                                    return Err(Error::InvalidShape(format!(
                                        "DeviceHop {from}->{to} plans {bytes} bytes but the activation holds {host_bytes}"
                                    )));
                                }
                            }
                            chain_has_standbys |= next_exec.has_standby_replicas();
                            chain_stages.push((next_start, next_end, next_device));
                            downstream_hops.push(hop_spec);
                            next_idx = range_idx.saturating_add(1);
                        }
                    }
                    let expected_len = hidden.len();
                    let fallback_state = (!downstream_hops.is_empty() && chain_has_standbys)
                        .then(|| (hidden.clone(), aux.clone()));
                    let req = RemoteLayerRangeRequest {
                        start_layer: start,
                        end_layer: end,
                        seq_pos,
                        batch_tokens,
                        hidden_size,
                        hidden_state: std::mem::take(hidden),
                        session_id: self.session_id.clone(),
                        tokens: include_tokens.then(|| tokens.to_vec()),
                        capture_speculative_snapshots,
                    };
                    match first_exec.forward_layer_range_chain_with_aux(
                        &req,
                        &aux,
                        &downstream_hops,
                    ) {
                        Ok((resp, next_aux)) => {
                            if resp.hidden_state.len() != expected_len {
                                return Err(Error::InvalidShape(format!(
                                    "executor {device} returned {} activation elements, expected {expected_len}",
                                    resp.hidden_state.len()
                                )));
                            }
                            *hidden = resp.hidden_state;
                            aux = next_aux;
                        }
                        Err(chain_err) => {
                            let Some((mut step_hidden, mut step_aux)) = fallback_state else {
                                return Err(chain_err);
                            };
                            if chain_err
                                .to_string()
                                .contains("not registered in [placement.peers]")
                            {
                                saw_ring_allowlist_rejection = true;
                            }
                            tracing::warn!(
                                start_layer = start,
                                chain_stages = chain_stages.len(),
                                seq_pos,
                                error = %chain_err,
                                "Ring chain forward failed on replicated pipeline; probing chain stages individually for hot-standby failover"
                            );
                            for (s_start, s_end, s_dev) in chain_stages {
                                let step_exec = self.executor(s_dev)?;
                                let step_req = RemoteLayerRangeRequest {
                                    start_layer: s_start,
                                    end_layer: s_end,
                                    seq_pos,
                                    batch_tokens,
                                    hidden_size,
                                    hidden_state: step_hidden,
                                    session_id: self.session_id.clone(),
                                    tokens: include_tokens.then(|| tokens.to_vec()),
                                    capture_speculative_snapshots,
                                };
                                let (step_resp, next_step_aux) =
                                    step_exec.forward_layer_range_with_aux(&step_req, &step_aux)?;
                                if step_resp.hidden_state.len() != expected_len {
                                    return Err(Error::InvalidShape(format!(
                                        "executor {s_dev} returned {} activation elements, expected {expected_len}",
                                        step_resp.hidden_state.len()
                                    )));
                                }
                                step_hidden = step_resp.hidden_state;
                                step_aux = next_step_aux;
                            }
                            *hidden = step_hidden;
                            aux = step_aux;
                        }
                    }
                    idx = next_idx;
                }
                Stage::Head { device } => {
                    self.executor(device)?;
                    idx = idx.saturating_add(1);
                }
            }
        }
        Ok(saw_ring_allowlist_rejection)
    }

    /// Runs a single batched (`M = K + 1`) greedy speculative verify pass (`L162.C.3`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `target_logits_out.len() != vocab_size`, and propagates
    /// any forward or rollback error.
    pub fn verify_speculative_draft_batch(
        &mut self,
        last_token: u32,
        draft_tokens: &[u32],
        target_logits_out: &mut [f32],
    ) -> Result<SpeculativePipelineVerifyResult> {
        self.verify_speculative_inner(last_token, draft_tokens, None, target_logits_out)
    }

    /// Runs a single batched (`M = K + 1`) speculative verify pass under `options` (`L162.F.3`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `target_logits_out.len() != vocab_size`, and propagates
    /// any forward, sampling, or rollback error.
    pub fn verify_speculative_draft_batch_with_options(
        &mut self,
        last_token: u32,
        draft_tokens: &[u32],
        options: &SamplingOptions,
        workspace: &mut SamplingWorkspace,
        target_logits_out: &mut [f32],
    ) -> Result<SpeculativePipelineVerifyResult> {
        self.verify_speculative_inner(
            last_token,
            draft_tokens,
            Some((options, workspace)),
            target_logits_out,
        )
    }

    fn verify_speculative_inner(
        &mut self,
        last_token: u32,
        draft_tokens: &[u32],
        sampling: Option<(&SamplingOptions, &mut SamplingWorkspace)>,
        target_logits_out: &mut [f32],
    ) -> Result<SpeculativePipelineVerifyResult> {
        let vocab_size = self.model.config.vocab_size;
        if target_logits_out.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "target_logits_out holds {} elements but vocab_size is {vocab_size}",
                target_logits_out.len()
            )));
        }
        let batch_len = draft_tokens.len().saturating_add(1);
        let mut batch = Vec::with_capacity(batch_len);
        batch.push(last_token);
        batch.extend_from_slice(draft_tokens);
        self.maybe_prewake_gpu();
        if !draft_tokens.is_empty() {
            self.stage_queue_spec_verify()?;
        }
        let start_seq_pos = self.seq_pos;
        let mut all_logits = vec![0.0_f32; batch_len.saturating_mul(vocab_size)];
        let (stages, hidden) =
            self.forward_multi_step_logits_and_hidden(&batch, &mut all_logits)?;
        self.score_logits_and_commit(
            ScoreWindowInputs {
                start_seq_pos,
                batch: &batch,
                draft_tokens,
                hidden: &hidden,
                all_logits: &mut all_logits,
                stages,
            },
            sampling,
            target_logits_out,
        )
    }

    fn evaluate_head_all_steps(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        all_step_logits_out: &mut [f32],
    ) -> Result<()> {
        if self.evaluate_head_gpu_if_available(hidden, batch_tokens, true, all_step_logits_out)? {
            return Ok(());
        }
        let hidden_size = self.model.config.hidden_size;
        let vocab_size = self.model.config.vocab_size;
        let total_logits_len = all_step_logits_out.len();
        let mut final_normed = vec![0.0_f32; hidden_size];
        for step_idx in 0..batch_tokens {
            let h_start = step_idx.saturating_mul(hidden_size);
            let h_end = h_start.saturating_add(hidden_size);
            let step_hidden = hidden.get(h_start..h_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "activation holds {} elements; step {step_idx} needs {h_start}..{h_end}",
                    hidden.len()
                ))
            })?;
            let l_start = step_idx.saturating_mul(vocab_size);
            let l_end = l_start.saturating_add(vocab_size);
            let step_logits = all_step_logits_out.get_mut(l_start..l_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "all_step_logits_out holds {total_logits_len} elements; step {step_idx} needs {l_start}..{l_end}"
                ))
            })?;
            self.model.norm.forward(step_hidden, &mut final_normed);
            self.model.project_final_head(&final_normed, step_logits);
        }
        Ok(())
    }

    /// Executes primary window `b0 = [last_token, w0_drafts..]` at `seq_pos = p`, snapshots worker
    /// slot [`OVERLAP_CHECKPOINT_SLOT`] at `p + 1 + K`, and fires continuation window
    /// `w1_drafts = [d_{K+1}..d_{2K}]` at `seq_pos = p + 1 + K` across all ring stages concurrently
    /// while evaluating `b0`'s full-vocabulary `lm_head` and verifying `w0_drafts` on the head node.
    ///
    /// On full hit (`w0` accepts all `K` drafts, hits no stop token, and its bonus equals `w1_drafts[0]`),
    /// immediately verifies `w1_drafts[1..]` from the already-computed hidden states (`up to 2K + 1`
    /// emitted tokens). Otherwise drains and discards `w1`, restoring exact causal state at `w0.committed_seq_pos`.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch, empty `w0_drafts`/`w1_drafts`, or primary forward/rollback failure.
    pub fn verify_overlapped_draft_windows(
        &mut self,
        last_token: u32,
        w0_drafts: &[u32],
        w1_drafts: &[u32],
        mut sampling: Option<(&SamplingOptions, &mut SamplingWorkspace)>,
        is_stop_token: &dyn Fn(u32) -> bool,
        target_logits_out: &mut [f32],
    ) -> Result<OverlappedVerifyOutcome> {
        let hidden_size = self.model.config.hidden_size;
        let vocab_size = self.model.config.vocab_size;
        if target_logits_out.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "target_logits_out holds {} elements but vocab_size is {vocab_size}",
                target_logits_out.len()
            )));
        }
        let b0_len = w0_drafts.len().saturating_add(1);
        let w1_len = w1_drafts.len();
        let w1_fits_context = self.seq_pos.saturating_add(b0_len).saturating_add(w1_len)
            <= self.effective_max_context();
        let Some(&w1_lead) = w1_fits_context.then(|| w1_drafts.first()).flatten() else {
            let first = match sampling {
                Some((opts, ws)) => self.verify_speculative_draft_batch_with_options(
                    last_token,
                    w0_drafts,
                    opts,
                    ws,
                    target_logits_out,
                )?,
                None => {
                    self.verify_speculative_draft_batch(last_token, w0_drafts, target_logits_out)?
                }
            };
            return Ok(OverlappedVerifyOutcome {
                first,
                second: None,
                overlap_hit: false,
            });
        };

        let start_seq_pos = self.seq_pos;
        let mut b0 = Vec::with_capacity(b0_len);
        b0.push(last_token);
        b0.extend_from_slice(w0_drafts);
        let w1_seq_pos = start_seq_pos.saturating_add(b0_len);
        let stages_w0 = self.plan.to_stages(hidden_size, b0_len);
        let stages_w1 = self.plan.to_stages(hidden_size, w1_len);
        let mut all_logits_w0 = vec![0.0_f32; b0_len.saturating_mul(vocab_size)];
        self.maybe_prewake_gpu();

        let (hidden_w0, w1_ring_res, saved_local_slots) = if let Some((h0, h1, saved_local)) =
            self.try_dispatch_ring_overlap_pair(&b0, w1_drafts, start_seq_pos, w1_seq_pos)?
        {
            self.evaluate_head_all_steps(&h0, b0_len, &mut all_logits_w0)?;
            (h0, Ok(h1), saved_local)
        } else {
            self.stage_queue_spec_verify()?;
            let mut h0 = vec![0.0_f32; b0_len.saturating_mul(hidden_size)];
            self.execute_with_standby_replay(
                &stages_w0,
                &b0,
                b0_len,
                KdaSnapshotCapture::SpeculativeVerify,
                &mut h0,
            )?;
            let saved_local = self.save_internal_overlap_slots()?;
            self.stage_queue_spec_verify()?;
            let (head_res, ring_res) = std::thread::scope(|scope| {
                let this: &Self = &*self;
                let stages_w1_ref = &stages_w1;
                let w1_handle = scope.spawn(move || -> Result<Vec<f32>> {
                    let mut h1 = vec![0.0_f32; w1_len.saturating_mul(hidden_size)];
                    this.execute_stages_at_seq_pos(
                        stages_w1_ref,
                        w1_drafts,
                        w1_len,
                        w1_seq_pos,
                        StageDispatchOptions {
                            ring: RingDispatchPolicy::AllowRing,
                            kda_snapshots: KdaSnapshotCapture::SpeculativeVerify,
                        },
                        &mut h1,
                    )?;
                    Ok(h1)
                });
                let h_res = this.evaluate_head_all_steps(&h0, b0_len, &mut all_logits_w0);
                let r_res = match w1_handle.join() {
                    Ok(res) => res,
                    Err(_panic) => Err(Error::Compute(
                        "overlapped w1 stage worker thread panicked".to_owned(),
                    )),
                };
                (h_res, r_res)
            });
            head_res?;
            (h0, ring_res, saved_local)
        };

        // Commit `b0` provisionally and verify `w0_drafts` + bonus token `b`.
        self.seq_pos = w1_seq_pos;
        self.token_history.extend_from_slice(&b0);
        let first_sampling = match sampling {
            Some((opts, ref mut ws)) => Some((opts, &mut **ws)),
            None => None,
        };
        let first = self.score_logits_and_commit(
            ScoreWindowInputs {
                start_seq_pos,
                batch: &b0,
                draft_tokens: w0_drafts,
                hidden: &hidden_w0,
                all_logits: &mut all_logits_w0,
                stages: stages_w0,
            },
            first_sampling,
            target_logits_out,
        )?;

        let full_w0_accept = first.draft_accepted_count == w0_drafts.len();
        let bonus_matches = first.accepted_tokens.last().copied() == Some(w1_lead);
        let hit_stop = first.accepted_tokens.iter().copied().any(is_stop_token);

        let hidden_w1_opt = match w1_ring_res {
            Ok(h1) if full_w0_accept && bonus_matches && !hit_stop => Some(h1),
            Ok(_discarded) => None,
            Err(err) => {
                tracing::debug!(error = %err, "discarded speculative w1 overlap error on cancel");
                None
            }
        };
        if let Some(hidden_w1) = hidden_w1_opt {
            let w1_tail = w1_drafts.get(1..).map_or(&[][..], |tail| tail);
            let mut all_logits_w1 = vec![0.0_f32; w1_len.saturating_mul(vocab_size)];
            self.evaluate_head_all_steps(&hidden_w1, w1_len, &mut all_logits_w1)?;
            self.seq_pos = w1_seq_pos.saturating_add(w1_len);
            self.token_history.extend_from_slice(w1_drafts);
            let second = self.score_logits_and_commit(
                ScoreWindowInputs {
                    start_seq_pos: w1_seq_pos,
                    batch: w1_drafts,
                    draft_tokens: w1_tail,
                    hidden: &hidden_w1,
                    all_logits: &mut all_logits_w1,
                    stages: stages_w1,
                },
                sampling,
                target_logits_out,
            )?;
            return Ok(OverlappedVerifyOutcome {
                first,
                second: Some(second),
                overlap_hit: true,
            });
        }

        // Cancel path (partial w0 accept, bonus mismatch, or EOS inside w0): restore local
        // overlap slot on full accept and unconditionally rewind every local + ring-entry stage.
        if full_w0_accept && saved_local_slots {
            self.restore_local_internal_overlap_slots()?;
        }
        self.rollback_to(first.committed_seq_pos)?;
        self.notify_rollback_session(first.committed_seq_pos)?;
        Ok(OverlappedVerifyOutcome {
            first,
            second: None,
            overlap_hit: false,
        })
    }

    fn try_dispatch_ring_overlap_pair(
        &mut self,
        b0: &[u32],
        w1: &[u32],
        p0: usize,
        p1: usize,
    ) -> Result<Option<RingOverlapPair>> {
        use super::layer_range_prefill::{MAX_STANDBY_REPLAY_ATTEMPTS, is_standby_replay_required};
        let segments = self.collect_wavefront_segments()?;
        if !segments.iter().any(WavefrontSegment::is_ring_chain) {
            return Ok(None);
        }
        let has_standbys = segments.iter().any(WavefrontSegment::has_standbys);
        for attempt in 0..=MAX_STANDBY_REPLAY_ATTEMPTS {
            self.stage_queue_spec_verify()?;
            let mut pair = [
                self.embed_speculative_microbatch(p0, b0)?,
                self.embed_speculative_microbatch(p1, w1)?,
            ];
            match self.dispatch_wavefront_segments(&segments, &mut pair, true) {
                Ok(saved_local) => {
                    let [m0, m1] = pair;
                    return Ok(Some((m0.hidden, m1.hidden, saved_local)));
                }
                Err(err)
                    if is_standby_replay_required(&err)
                        && self.seq_pos > 0
                        && attempt < MAX_STANDBY_REPLAY_ATTEMPTS =>
                {
                    tracing::warn!(attempt, error = %err, "Replaying prefix after standby promotion during 2-lap ring overlap");
                    self.replay_token_history_from_zero()?;
                }
                Err(err)
                    if has_standbys
                        && err
                            .to_string()
                            .contains("not registered in [placement.peers]") =>
                {
                    self.force_star_after_ring_rejection = true;
                    return Ok(None);
                }
                Err(err) => return Err(err),
            }
        }
        Err(Error::Compute(
            "exceeded hot-standby replay attempts during 2-lap ring overlap".to_owned(),
        ))
    }

    fn save_internal_overlap_slots(&self) -> Result<bool> {
        let mut saved_local = true;
        self.for_each_control_target_allow_err(|dev, exec, sid| {
            if let Err(err) = exec.save_checkpoint_slot(sid, INTERNAL_OVERLAP_CHECKPOINT_SLOT) {
                tracing::debug!(device = dev, error = %err, "overlap slot save skipped");
                if self.is_local_device(dev) {
                    saved_local = false;
                }
            }
        })?;
        Ok(saved_local)
    }

    fn restore_local_internal_overlap_slots(&self) -> Result<()> {
        self.for_each_control_target_allow_err(|dev, exec, sid| {
            if self.is_local_device(dev)
                && let Err(err) = exec.load_checkpoint_slot(sid, INTERNAL_OVERLAP_CHECKPOINT_SLOT)
            {
                tracing::debug!(device = dev, error = %err, "local overlap slot restore deferred");
            }
        })
    }

    fn for_each_control_target_allow_err(
        &self,
        mut f: impl FnMut(usize, &dyn super::LayerRangeExecutor, Option<&str>),
    ) -> Result<()> {
        let sid = self.session_id.as_deref();
        let (targets, downstream) = self.partition_control_devices()?;
        for dev in downstream {
            self.executor(dev)?.clear_pending_control(sid);
        }
        for dev in targets {
            f(dev, self.executor(dev)?.as_ref(), sid);
        }
        Ok(())
    }

    fn is_local_device(&self, dev: usize) -> bool {
        self.plan.ranges.iter().any(|r| {
            r.device == dev
                && self
                    .executors
                    .get(dev)
                    .is_some_and(|ex| ex.ring_hop_spec(r.start, r.end).is_none())
        })
    }

    fn score_logits_and_commit(
        &mut self,
        inputs: ScoreWindowInputs<'_>,
        mut sampling: Option<(&SamplingOptions, &mut SamplingWorkspace)>,
        target_logits_out: &mut [f32],
    ) -> Result<SpeculativePipelineVerifyResult> {
        let ScoreWindowInputs {
            start_seq_pos,
            batch,
            draft_tokens,
            hidden,
            all_logits,
            stages,
        } = inputs;
        let vocab_size = self.model.config.vocab_size;
        let draft_count = draft_tokens.len();
        let batch_len = batch.len();
        let total_logits_elems = all_logits.len();
        let mut accepted_tokens = Vec::with_capacity(batch_len);
        let mut draft_accepted_count = 0usize;

        for (step_idx, &draft_tok) in draft_tokens.iter().enumerate() {
            let row_start = step_idx.saturating_mul(vocab_size);
            let row_end = row_start.saturating_add(vocab_size);
            let step_logits = all_logits.get_mut(row_start..row_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "all_logits holds {total_logits_elems} elements; step {step_idx} needs {row_start}..{row_end}"
                ))
            })?;
            let target_tok = if let Some((opts, ref mut ws)) = sampling {
                target_logits_out.copy_from_slice(step_logits);
                let history_len = start_seq_pos.saturating_add(1).saturating_add(step_idx);
                let history_slice = self.token_history.get(..history_len).ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "token_history holds {} elements; step {step_idx} needs ..{history_len}",
                        self.token_history.len()
                    ))
                })?;
                ws.sample_token_step(step_logits, history_slice, opts, None, None)?
            } else {
                argmax_logits(step_logits)
            };
            if target_tok == draft_tok {
                accepted_tokens.push(draft_tok);
                draft_accepted_count = draft_accepted_count.saturating_add(1);
            } else {
                accepted_tokens.push(target_tok);
                let committed_len = step_idx.saturating_add(1);
                let committed_seq_pos = start_seq_pos.saturating_add(committed_len);
                self.rollback_to(committed_seq_pos)?;
                self.commit_mtp_verified_prefix(start_seq_pos, batch, hidden, committed_len)?;
                if sampling.is_none() {
                    target_logits_out.copy_from_slice(step_logits);
                }
                self.observe_mtp_verified_token(target_tok);
                return Ok(SpeculativePipelineVerifyResult {
                    accepted_tokens,
                    draft_accepted_count,
                    committed_seq_pos,
                    stages,
                });
            }
        }

        let bonus_start = draft_count.saturating_mul(vocab_size);
        let bonus_end = bonus_start.saturating_add(vocab_size);
        let bonus_logits = all_logits.get_mut(bonus_start..bonus_end).ok_or_else(|| {
            Error::InvalidShape(format!(
                "all_logits holds {total_logits_elems} elements; bonus step {draft_count} needs {bonus_start}..{bonus_end}"
            ))
        })?;
        let bonus_tok = if let Some((opts, ws)) = sampling {
            target_logits_out.copy_from_slice(bonus_logits);
            let bonus_history_len = start_seq_pos.saturating_add(batch_len);
            let bonus_history = self.token_history.get(..bonus_history_len).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "token_history holds {} elements; bonus step needs ..{bonus_history_len}",
                    self.token_history.len()
                ))
            })?;
            ws.sample_token_step(bonus_logits, bonus_history, opts, None, None)?
        } else {
            target_logits_out.copy_from_slice(bonus_logits);
            argmax_logits(bonus_logits)
        };
        accepted_tokens.push(bonus_tok);
        let committed_seq_pos = start_seq_pos.saturating_add(batch_len);
        self.commit_mtp_verified_prefix(start_seq_pos, batch, hidden, batch_len)?;
        self.observe_mtp_verified_token(bonus_tok);
        Ok(SpeculativePipelineVerifyResult {
            accepted_tokens,
            draft_accepted_count,
            committed_seq_pos,
            stages,
        })
    }
}

struct ScoreWindowInputs<'a> {
    start_seq_pos: usize,
    batch: &'a [u32],
    draft_tokens: &'a [u32],
    hidden: &'a [f32],
    all_logits: &'a mut [f32],
    stages: Vec<Stage>,
}

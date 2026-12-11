//! Wavefront micro-batch prefill pipelining (hybrid head+ring streaming overlap, ring batch
//! windows, and star multi-stage fallback) for [`LayerRangePipeline`].

use std::sync::{Arc, mpsc};

use flm_common::{Error, Result};

use super::{
    MAX_STANDBY_REPLAY_ATTEMPTS, PrefillMicrobatch, WAVEFRONT_STAGE_CHANNEL_BOUND,
    WavefrontSegment, is_standby_replay_required,
};
use crate::device::{
    LayerRange, LayerRangeExecutor, LayerRangePipeline, RemoteLayerRangeRequest, RingHopSpec,
    Stage,
    layer_range::{INTERNAL_OVERLAP_CHECKPOINT_SLOT, LayerRangeAuxiliaryState},
};

/// Maximum micro-batches packed into one contiguous ring wavefront batch call during prefill.
const MAX_RING_WAVEFRONT_WINDOW: usize = 16;
const MIN_RING_WAVEFRONT_WINDOW: usize = 2; // entry hop plus one downstream hop
/// Lower bound for auto-tuned wavefront prefill micro-batch sizing so short prompts stay in a
/// single ring sweep and long prompts split into efficient `>= 16`-token waves.
pub const MIN_AUTO_MICROBATCH_TOKENS: usize = 16;
/// Target waves-per-stage multiplier used to auto-tune prefill micro-batch token size.
const AUTO_MICROBATCH_WAVES_PER_STAGE: usize = 2;

enum WavefrontStageOutcome {
    Completed,
    PeerAborted,
    Failed(Error),
}

type StarStageChannels = (
    mpsc::Receiver<PrefillMicrobatch>,
    Option<mpsc::SyncSender<PrefillMicrobatch>>,
    Option<mpsc::SyncSender<(usize, Vec<f32>)>>,
);

/// Computes the effective wavefront micro-batch token size for `total_tokens` across `num_stages`.
#[must_use]
pub fn auto_tune_prefill_microbatch(
    total_tokens: usize,
    num_stages: usize,
    max_microbatch_tokens: usize,
) -> usize {
    let target_waves = num_stages.saturating_mul(AUTO_MICROBATCH_WAVES_PER_STAGE);
    let min_auto_prompt = target_waves.saturating_mul(MIN_AUTO_MICROBATCH_TOKENS);
    if num_stages > 1
        && max_microbatch_tokens > MIN_AUTO_MICROBATCH_TOKENS
        && total_tokens >= min_auto_prompt
    {
        total_tokens
            .div_euclid(target_waves)
            .clamp(MIN_AUTO_MICROBATCH_TOKENS, max_microbatch_tokens)
    } else {
        max_microbatch_tokens
    }
}

impl LayerRangePipeline {
    /// Prefills `tokens` using concurrent wavefront micro-batch pipelining across stages,
    /// auto-tuning micro-batch size for multi-stage pipelines and delegating to [`Self::forward`]
    /// when `tokens.len() <= effective_microbatch` or single-stage.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or any stage execution error.
    pub fn forward_prefill_pipelined(
        &mut self,
        tokens: &[u32],
        microbatch_tokens: usize,
        out_logits: &mut [f32],
    ) -> Result<Vec<Stage>> {
        let (hidden_size, vocab_size) =
            (self.model.config.hidden_size, self.model.config.vocab_size);
        if tokens.is_empty() || out_logits.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "invalid prefill shape: tokens={}, logits={} (vocab={vocab_size})",
                tokens.len(),
                out_logits.len()
            )));
        }
        if microbatch_tokens == 0 {
            return Err(Error::InvalidArgument(
                "microbatch_tokens must be >= 1".to_owned(),
            ));
        }
        self.ensure_within_fitted_context(tokens.len())?;
        let num_stages = self.plan.ranges.len();
        let effective_microbatch =
            auto_tune_prefill_microbatch(tokens.len(), num_stages, microbatch_tokens);
        if tokens.len() <= effective_microbatch || num_stages <= 1 {
            return self.forward(tokens, out_logits);
        }
        self.executor(self.plan.embed_device)?;
        self.executor(self.plan.head_device)?;
        for range in &self.plan.ranges {
            self.executor(range.device)?;
        }
        let (start_seq_pos, capture_all) = (self.seq_pos, self.is_mtp_enabled());
        for attempt in 0..=MAX_STANDBY_REPLAY_ATTEMPTS {
            match self.run_wavefront_once(tokens, effective_microbatch, capture_all) {
                Ok((last_bt, last_h, full_h)) => {
                    self.evaluate_head(&last_h, last_bt, out_logits)?;
                    if let Some(ref all_h) = full_h {
                        self.advance_mtp_with_verified_batch(start_seq_pos, tokens, all_h)?;
                    }
                    self.seq_pos = self.seq_pos.saturating_add(tokens.len());
                    self.token_history.extend_from_slice(tokens);
                    return Ok(self.plan.to_stages(hidden_size, tokens.len()));
                }
                Err(err)
                    if is_standby_replay_required(&err)
                        && attempt < MAX_STANDBY_REPLAY_ATTEMPTS =>
                {
                    tracing::warn!(attempt, error = %err, "Standby promoted during wavefront prefill");
                    if self.seq_pos > 0 {
                        self.replay_token_history_from_zero()?;
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(Error::Compute(format!(
            "exceeded standby replay limit ({MAX_STANDBY_REPLAY_ATTEMPTS})"
        )))
    }

    pub(in crate::device) fn dispatch_wavefront_segments(
        &self,
        segments: &[WavefrontSegment],
        batch: &mut [PrefillMicrobatch],
        save_local_overlap_after_first: bool,
    ) -> Result<bool> {
        let hidden_size = self.model.config.hidden_size;
        let sid = self.session_id.as_deref();
        let mut saved_local = true;
        for seg in segments {
            match seg {
                WavefrontSegment::Single(r) => {
                    let exec = self.executor(r.device)?;
                    for (bi, mb) in batch.iter_mut().enumerate() {
                        exec_stage_microbatch(
                            exec.as_ref(),
                            *r,
                            hidden_size,
                            self.session_id.as_deref(),
                            mb,
                        )?;
                        if save_local_overlap_after_first
                            && bi == 0
                            && exec.ring_hop_spec(r.start, r.end).is_none()
                            && let Err(err) =
                                exec.save_checkpoint_slot(sid, INTERNAL_OVERLAP_CHECKPOINT_SLOT)
                        {
                            tracing::debug!(device = r.device, error = %err, "overlap save skipped");
                            saved_local = false;
                        }
                    }
                }
                WavefrontSegment::RingChain {
                    first, downstream, ..
                } => {
                    let reqs: Vec<_> = batch
                        .iter_mut()
                        .map(|mb| {
                            mb.take_request_with_aux(
                                *first,
                                hidden_size,
                                self.session_id.as_deref(),
                            )
                        })
                        .collect();
                    let resps = self
                        .executor(first.device)?
                        .forward_layer_range_chain_wavefront_with_aux(&reqs, downstream)?;
                    if resps.len() != batch.len() {
                        return Err(Error::InvalidShape(format!(
                            "ring wavefront returned {} responses for {} items",
                            resps.len(),
                            batch.len()
                        )));
                    }
                    for (mb, (resp, out_aux)) in batch.iter_mut().zip(resps) {
                        mb.set_response_with_aux(
                            resp.hidden_state,
                            out_aux,
                            hidden_size,
                            first.device,
                        )?;
                    }
                }
            }
        }
        Ok(saved_local)
    }

    fn run_wavefront_once(
        &mut self,
        tokens: &[u32],
        microbatch_tokens: usize,
        capture_all_chunks: bool,
    ) -> Result<(usize, Vec<f32>, Option<Vec<f32>>)> {
        let mut chunks = Vec::with_capacity(tokens.len().div_ceil(microbatch_tokens));
        let mut pos = self.seq_pos;
        for chunk in tokens.chunks(microbatch_tokens) {
            chunks.push((pos, chunk));
            pos = pos.saturating_add(chunk.len());
        }
        let segments = self.collect_wavefront_segments()?;
        if segments.iter().any(WavefrontSegment::is_ring_chain) {
            match self.run_wavefront_ring_once(&segments, &chunks, tokens.len(), capture_all_chunks)
            {
                Ok(out) => return Ok(out),
                Err(err)
                    if !is_standby_replay_required(&err)
                        && segments.iter().any(WavefrontSegment::has_standbys) =>
                {
                    if err
                        .to_string()
                        .contains("not registered in [placement.peers]")
                    {
                        self.force_star_after_ring_rejection = true;
                    }
                    tracing::warn!(error = %err, "Ring wavefront fell back to star wavefront");
                }
                Err(err) => return Err(err),
            }
        }
        self.run_wavefront_star_once(&chunks, tokens.len(), capture_all_chunks)
    }

    fn run_wavefront_ring_once(
        &self,
        segments: &[WavefrontSegment],
        chunks: &[(usize, &[u32])],
        total_tokens: usize,
        capture_all_chunks: bool,
    ) -> Result<(usize, Vec<f32>, Option<Vec<f32>>)> {
        if let [
            WavefrontSegment::Single(head_range),
            WavefrontSegment::RingChain {
                first, downstream, ..
            },
        ] = segments
        {
            return self.run_wavefront_hybrid_head_ring_once(
                *head_range,
                *first,
                downstream,
                chunks,
                total_tokens,
                capture_all_chunks,
            );
        }
        let hidden_size = self.model.config.hidden_size;
        let max_hops = segments
            .iter()
            .map(|seg| match seg {
                WavefrontSegment::Single(_) => 1,
                WavefrontSegment::RingChain { downstream, .. } => downstream.len() + 1,
            })
            .max()
            .unwrap_or(MIN_RING_WAVEFRONT_WINDOW)
            .clamp(MIN_RING_WAVEFRONT_WINDOW, MAX_RING_WAVEFRONT_WINDOW);
        let mut full_hidden = capture_all_chunks
            .then(|| Vec::with_capacity(total_tokens.saturating_mul(hidden_size)));
        let mut last_pair = None;
        for window in chunks.chunks(max_hops) {
            let mut batch = Vec::with_capacity(window.len());
            for &(seq_pos, slice) in window {
                batch.push(self.embed_microbatch(seq_pos, slice)?);
            }
            let saved = self.dispatch_wavefront_segments(segments, &mut batch, false)?;
            tracing::trace!(
                saved,
                chunks = batch.len(),
                "dispatched ring wavefront window"
            );
            for mb in batch {
                if let Some(ref mut all) = full_hidden {
                    all.extend_from_slice(&mb.hidden);
                }
                last_pair = Some((mb.batch_tokens, mb.hidden));
            }
        }
        let (bt, h) = last_pair.ok_or_else(|| {
            Error::Compute("ring wavefront prefill delivered zero micro-batches".to_owned())
        })?;
        Ok((bt, h, full_hidden))
    }

    /// Overlaps a hybrid head stage (`Phone 0`) concurrently with a downstream worker ring chain
    /// (`Phone 1..N-1`) by streaming each micro-batch over a bounded channel as soon as the head
    /// stage completes it, eliminating head-vs-ring bubbles across the entire prefill prompt.
    fn run_wavefront_hybrid_head_ring_once(
        &self,
        head_range: LayerRange,
        ring_first: LayerRange,
        downstream: &[RingHopSpec],
        chunks: &[(usize, &[u32])],
        total_tokens: usize,
        capture_all_chunks: bool,
    ) -> Result<(usize, Vec<f32>, Option<Vec<f32>>)> {
        let hidden_size = self.model.config.hidden_size;
        let head_exec = Arc::clone(self.executor(head_range.device)?);
        let ring_exec = Arc::clone(self.executor(ring_first.device)?);
        let expected_chunks = chunks.len();
        let (tx, rx) = mpsc::sync_channel::<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>(
            WAVEFRONT_STAGE_CHANNEL_BOUND,
        );

        let (head_err, ring_res) = std::thread::scope(|scope| {
            let consumer = scope.spawn(move || {
                ring_exec.forward_layer_range_chain_wavefront_stream_with_aux(
                    rx,
                    expected_chunks,
                    downstream,
                )
            });
            let mut producer_err: Option<Error> = None;
            for &(seq_pos, slice) in chunks {
                let mut mb = match self.embed_microbatch(seq_pos, slice) {
                    Ok(item) => item,
                    Err(err) => {
                        producer_err = Some(err);
                        break;
                    }
                };
                if let Err(err) = exec_stage_microbatch(
                    head_exec.as_ref(),
                    head_range,
                    hidden_size,
                    self.session_id.as_deref(),
                    &mut mb,
                ) {
                    producer_err = Some(err);
                    break;
                }
                let ring_item =
                    mb.take_request_with_aux(ring_first, hidden_size, self.session_id.as_deref());
                if let Err(err) = tx.send(ring_item) {
                    tracing::debug!(
                        seq_pos,
                        error = %err,
                        "hybrid head-ring wavefront consumer closed early"
                    );
                    break;
                }
            }
            drop(tx);
            let consumer_res = match consumer.join() {
                Ok(res) => res,
                Err(_panic) => Err(Error::Compute(
                    "hybrid head-ring wavefront consumer thread panicked".to_owned(),
                )),
            };
            (producer_err, consumer_res)
        });

        let resps = match (head_err, ring_res) {
            (_, Err(ring_err)) if is_standby_replay_required(&ring_err) => return Err(ring_err),
            (Some(err), _) => return Err(err),
            (None, Err(ring_err)) => return Err(ring_err),
            (None, Ok(resps)) => resps,
        };
        if resps.len() != chunks.len() {
            return Err(Error::InvalidShape(format!(
                "hybrid ring wavefront returned {} responses for {} micro-batches",
                resps.len(),
                chunks.len()
            )));
        }
        let mut full_hidden = capture_all_chunks
            .then(|| Vec::with_capacity(total_tokens.saturating_mul(hidden_size)));
        let mut last_pair = None;
        for (&(_, slice), (resp, _out_aux)) in chunks.iter().zip(resps) {
            let bt = slice.len();
            let expected_elems = bt.saturating_mul(hidden_size);
            if resp.hidden_state.len() != expected_elems {
                return Err(Error::InvalidShape(format!(
                    "executor {} returned {} elements, expected {expected_elems}",
                    ring_first.device,
                    resp.hidden_state.len()
                )));
            }
            if let Some(ref mut all) = full_hidden {
                all.extend_from_slice(&resp.hidden_state);
            }
            last_pair = Some((bt, resp.hidden_state));
        }
        let (bt, h) = last_pair.ok_or_else(|| {
            Error::Compute("hybrid ring wavefront prefill delivered zero micro-batches".to_owned())
        })?;
        Ok((bt, h, full_hidden))
    }

    fn run_wavefront_star_once(
        &self,
        chunks: &[(usize, &[u32])],
        total_tokens: usize,
        capture_all_chunks: bool,
    ) -> Result<(usize, Vec<f32>, Option<Vec<f32>>)> {
        let hidden_size = self.model.config.hidden_size;
        let (num_stages, num_chunks) = (self.plan.ranges.len(), chunks.len());
        let (mut txs, mut rxs) = (
            Vec::with_capacity(num_stages),
            Vec::with_capacity(num_stages),
        );
        for _ in 0..num_stages {
            let (tx, rx) = mpsc::sync_channel::<PrefillMicrobatch>(WAVEFRONT_STAGE_CHANNEL_BOUND);
            txs.push(Some(tx));
            rxs.push(rx);
        }
        let tail_cap = if capture_all_chunks {
            num_chunks.max(1)
        } else {
            1
        };
        let (final_tx, final_rx) = mpsc::sync_channel::<(usize, Vec<f32>)>(tail_cap);
        let entry_tx = txs
            .first_mut()
            .and_then(Option::take)
            .ok_or_else(|| Error::Config("wavefront pipeline has no entry channel".to_owned()))?;
        let mut next_txs: Vec<_> = txs.into_iter().skip(1).collect();
        next_txs.push(None);
        let mut final_tx_opt = Some(final_tx);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_stages);
            for (i, ((&range, rx), next_tx)) in
                self.plan.ranges.iter().zip(rxs).zip(next_txs).enumerate()
            {
                let exec = Arc::clone(self.executor(range.device)?);
                let tail_tx = (i + 1 == num_stages).then(|| final_tx_opt.take()).flatten();
                let sid = self.session_id.as_deref();
                handles.push(scope.spawn(move || {
                    run_star_stage(
                        exec.as_ref(),
                        (range, hidden_size, num_chunks, capture_all_chunks),
                        sid,
                        (rx, next_tx, tail_tx),
                    )
                }));
            }
            let mut feed_error: Option<Error> = None;
            for &(seq_pos, slice) in chunks {
                let mb = match self.embed_microbatch(seq_pos, slice) {
                    Ok(item) => item,
                    Err(err) => {
                        feed_error = Some(err);
                        break;
                    }
                };
                if let Err(err) = entry_tx.send(mb) {
                    tracing::debug!(seq_pos, error = %err, "wavefront entry closed");
                    break;
                }
            }
            drop(entry_tx);
            let mut primary_error: Option<Error> = None;
            for (i, handle) in handles.into_iter().enumerate() {
                match handle.join() {
                    Ok(WavefrontStageOutcome::Failed(err))
                        if is_standby_replay_required(&err) || primary_error.is_none() =>
                    {
                        primary_error = Some(err);
                    }
                    Ok(
                        WavefrontStageOutcome::Completed
                        | WavefrontStageOutcome::PeerAborted
                        | WavefrontStageOutcome::Failed(_),
                    ) => {}
                    Err(_panic) if primary_error.is_none() => {
                        primary_error =
                            Some(Error::Compute(format!("wavefront stage {i} panicked")));
                    }
                    Err(_panic) => {}
                }
            }
            if let Some(err) = primary_error.or(feed_error) {
                return Err(err);
            }
            collect_star_tail_outputs(
                &final_rx,
                num_chunks,
                total_tokens,
                hidden_size,
                capture_all_chunks,
            )
        })
    }
}

fn collect_star_tail_outputs(
    final_rx: &mpsc::Receiver<(usize, Vec<f32>)>,
    num_chunks: usize,
    total_tokens: usize,
    hidden_size: usize,
    capture_all_chunks: bool,
) -> Result<(usize, Vec<f32>, Option<Vec<f32>>)> {
    let mut full_hidden =
        capture_all_chunks.then(|| Vec::with_capacity(total_tokens.saturating_mul(hidden_size)));
    let mut last_pair = None;
    for _ in 0..(if capture_all_chunks { num_chunks } else { 1 }) {
        let (bt, chunk_h) = final_rx
            .recv()
            .map_err(|e| Error::Compute(format!("wavefront missing activation: {e}")))?;
        if let Some(ref mut all) = full_hidden {
            all.extend_from_slice(&chunk_h);
        }
        last_pair = Some((bt, chunk_h));
    }
    let (bt, h) = last_pair.ok_or_else(|| {
        Error::Compute("wavefront prefill delivered zero micro-batches".to_owned())
    })?;
    Ok((bt, h, full_hidden))
}

fn run_star_stage(
    executor: &dyn LayerRangeExecutor,
    meta: (LayerRange, usize, usize, bool),
    session_id: Option<&str>,
    chans: StarStageChannels,
) -> WavefrontStageOutcome {
    let (range, hidden_size, num_chunks, capture_all) = meta;
    let (rx, next_tx, tail_tx) = chans;
    for chunk_idx in 0..num_chunks {
        let mut mb = match rx.recv() {
            Ok(item) => item,
            Err(err) => {
                tracing::trace!(error = %err, "wavefront upstream closed");
                return WavefrontStageOutcome::PeerAborted;
            }
        };
        if let Err(err) = exec_stage_microbatch(executor, range, hidden_size, session_id, &mut mb) {
            return WavefrontStageOutcome::Failed(err);
        }
        if let Some(ref dn) = next_tx {
            if let Err(err) = dn.send(mb) {
                tracing::trace!(error = %err, "wavefront downstream closed");
                return WavefrontStageOutcome::PeerAborted;
            }
        } else if (capture_all || chunk_idx + 1 == num_chunks)
            && let Some(ref out_tx) = tail_tx
            && let Err(err) = out_tx.send((mb.batch_tokens, mb.hidden))
        {
            tracing::trace!(error = %err, "wavefront tail closed");
            return WavefrontStageOutcome::PeerAborted;
        }
    }
    WavefrontStageOutcome::Completed
}

impl PrefillMicrobatch {
    pub(super) fn take_request_with_aux(
        &mut self,
        range: LayerRange,
        hidden_size: usize,
        session_id: Option<&str>,
    ) -> (RemoteLayerRangeRequest, LayerRangeAuxiliaryState) {
        let req = RemoteLayerRangeRequest {
            start_layer: range.start,
            end_layer: range.end,
            seq_pos: self.seq_pos,
            batch_tokens: self.batch_tokens,
            hidden_size,
            hidden_state: std::mem::take(&mut self.hidden),
            session_id: session_id.map(str::to_owned),
            tokens: self.tokens.clone(),
            capture_speculative_snapshots: self.kda_snapshots.is_enabled(),
        };
        let aux = std::mem::take(&mut self.aux);
        (req, aux)
    }

    pub(super) fn set_response_with_aux(
        &mut self,
        hidden: Vec<f32>,
        aux: LayerRangeAuxiliaryState,
        hidden_size: usize,
        device: usize,
    ) -> Result<()> {
        let expected = self.batch_tokens.saturating_mul(hidden_size);
        if hidden.len() != expected {
            return Err(Error::InvalidShape(format!(
                "executor {device} returned {} elements, expected {expected}",
                hidden.len()
            )));
        }
        self.hidden = hidden;
        self.aux = aux;
        Ok(())
    }
}

fn exec_stage_microbatch(
    exec: &dyn LayerRangeExecutor,
    range: LayerRange,
    hidden_size: usize,
    session_id: Option<&str>,
    mb: &mut PrefillMicrobatch,
) -> Result<()> {
    let (req, aux) = mb.take_request_with_aux(range, hidden_size, session_id);
    let (resp, next_aux) = exec.forward_layer_range_with_aux(&req, &aux)?;
    mb.set_response_with_aux(resp.hidden_state, next_aux, hidden_size, range.device)
}
